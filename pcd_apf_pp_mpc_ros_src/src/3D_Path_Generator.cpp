#include <ros/ros.h>
#include <nav_msgs/Path.h>
#include <visualization_msgs/Marker.h>
#include <std_srvs/Trigger.h>
#include <std_msgs/Float32MultiArray.h>
#include <geometry_msgs/PoseStamped.h>
#include <tf2/LinearMath/Quaternion.h>

#include <vector>
#include <string>
#include <fstream>
#include <sstream>
#include <cmath>
#include <algorithm>


#include <visualization_msgs/MarkerArray.h>




namespace catmull_rom_path_generator {


// ============================================================
//  3D point
// ============================================================
struct Point3D {
    double x, y, z;

    Point3D() : x(0.0), y(0.0), z(0.0) {}
    Point3D(double x_, double y_, double z_) : x(x_), y(y_), z(z_) {}

    Point3D operator+(const Point3D& o) const { return Point3D(x + o.x, y + o.y, z + o.z); }
    Point3D operator-(const Point3D& o) const { return Point3D(x - o.x, y - o.y, z - o.z); }
    Point3D operator*(double s)         const { return Point3D(x * s, y * s, z * s); }

    double norm() const { return std::sqrt(x * x + y * y + z * z); }     // 欧氏距离 sqrt(x²+y²+z²)
};


/// Per-point metadata published in parallel with nav_msgs::Path
struct PathMetadata {
    double curvature;   ///< 2D curvature (1/m)                              2D曲率(1/m)，用于转弯减速
    double pitch;       ///< Pitch angle (rad)                                俯仰角(rad)，含正负
    double slope;       ///< |pitch| (rad)                                    坡度=|pitch|，用于爬楼减速
    double velocity;    ///< Recommended linear velocity (m/s)                  // 建议速度(m/s)
    int    segment_id;  ///< Which raw-waypoint segment this point belongs to   // 属于哪段原始航点
    double t_param;     ///< Parameter t in [0,1] within the segment            // 段内参数t∈[0,1]
    double arc_length;  ///< Cumulative arc length from path start (m)          // 累积弧长(m)，用于Pure Pursuit前视距离
};



// ============================================================
//  CatmullRomPathGenerator class
// ============================================================
class CatmullRomPathGenerator {
public:
    CatmullRomPathGenerator(ros::NodeHandle& nh, ros::NodeHandle& pnh)
        : nh_(nh), pnh_(pnh) {

        // ---- Load parameters ----
        pnh_.param<std::string>("waypoint_file", waypoint_file_,
                                "/tmp/stair_waypoints.csv");
        pnh_.param<std::string>("frame_id",      frame_id_,      "map");
        pnh_.param<double>("resolution",         resolution_,    0.05);       // m
        pnh_.param<double>("max_velocity",       max_velocity_,  0.20);       // m/s
        pnh_.param<double>("min_velocity",      min_velocity_,  0.05);        // m/s
        pnh_.param<double>("max_slope",         max_slope_,     M_PI / 6);    // 30°
        pnh_.param<double>("curvature_gain",    curvature_gain_, 5.0);
        pnh_.param<double>("marker_scale",      marker_scale_,  0.10);
        pnh_.param<int>   ("velocity_smoothing_window",
                           velocity_smoothing_window_, 5);
        pnh_.param<double>("dedup_threshold",   dedup_threshold_, 0.01);  // 1 cm

        // publishers (latched) 
        path_pub_            = nh_.advertise<nav_msgs::Path>("/planned_3d_path", 1, true);
        waypoint_marker_pub_ = nh_.advertise<visualization_msgs::MarkerArray>(
                                  "/raw_waypoints", 1, true);
        metadata_pub_        = nh_.advertise<std_msgs::Float32MultiArray>(
                                  "/path_metadata", 1, true);

        // 3. 注册重载服务
        reload_srv_ = nh_.advertiseService(
            "/catmull_rom/reload_path",
            &CatmullRomPathGenerator::handleReload, this);

        // ROS_INFO("========================================");
        // ROS_INFO("CatmullRomPathGenerator (Centripetal) ready");
        // ROS_INFO("  waypoint_file : %s", waypoint_file_.c_str());
        // ROS_INFO("  frame_id      : %s", frame_id_.c_str());
        // ROS_INFO("  resolution    : %.3f m", resolution_);
        // ROS_INFO("  velocity range: [%.2f, %.2f] m/s", min_velocity_, max_velocity_);
        // ROS_INFO("  max_slope     : %.2f deg", max_slope_ * 180.0 / M_PI);
        // ROS_INFO("  smoothing win : %d", velocity_smoothing_window_);
        // ROS_INFO("  dedup thresh  : %.3f m", dedup_threshold_);
        // ROS_INFO("========================================");

        // 4. 立即生成一次路径 
        run();
    }

    // main 
    void run()
    {
        // 1. Load waypoints
        std::vector<Point3D> raw_points = loadWaypoints(waypoint_file_);
        if (raw_points.size() < 2) {
            ROS_ERROR("Need at least 2 waypoints to generate a path (got %lu)",
                      raw_points.size());

            nav_msgs::Path empty_path;
            empty_path.header.frame_id = frame_id_;
            empty_path.header.stamp = ros::Time::now();
            path_pub_.publish(empty_path);
            return;
        }

        // 2. Deduplicate
        std::vector<Point3D> dedup_points = deduplicateWaypoints(raw_points);
        if (dedup_points.size() < 2) {
            ROS_ERROR("After dedup, fewer than 2 waypoints remain");
            return;
        }

        // 3. Mirror-extrapolate boundary points
        std::vector<Point3D> ext_points = extendWaypoints(dedup_points);
        if (ext_points.size() < 4) {   
            ROS_ERROR("extendWaypoints returned only %lu points (need >= 4)",
                    ext_points.size());
            return;
        }

        // 4. Generate smooth path
        std::vector<PathMetadata> metadata;
        nav_msgs::Path path_msg = generateSmoothPath(ext_points, dedup_points, metadata);

        // 5. Publish
        path_pub_.publish(path_msg);
        publishWaypointMarkers(dedup_points);
        publishMetadata(metadata);

        ROS_INFO("Path generated: %lu poses, total length = %.2f m",
                 path_msg.poses.size(),
                 metadata.empty() ? 0.0 : metadata.back().arc_length);
    }

private:
    // ---------------- Configuration ----------------
    std::string waypoint_file_;
    double resolution_;
    double max_velocity_;
    double min_velocity_;
    double max_slope_;
    double curvature_gain_;
    std::string frame_id_;
    double marker_scale_;
    int    velocity_smoothing_window_;
    double dedup_threshold_;

    // ---------------- ROS interfaces ----------------
    ros::NodeHandle nh_;
    ros::NodeHandle pnh_;
    ros::Publisher  path_pub_;
    ros::Publisher  waypoint_marker_pub_;
    ros::Publisher  metadata_pub_;
    ros::ServiceServer reload_srv_;


    // ============================================================
    // CSV loading (robust: header / comment / comma / space)
    // x,y,z
    // 0.0,1.0,0.0
    // 0.5 1.5 0.15      ← 支持空格分隔
    // 1.0, 2.0, 0.30    ← 支持逗号后带空格
    std::vector<Point3D> loadWaypoints(const std::string& path) {
        std::vector<Point3D> pts;
        std::ifstream file(path);
        if (!file.is_open()) {
            ROS_ERROR("Failed to open waypoint file: %s", path.c_str());
            return pts;
        }

        std::string line;
        size_t line_num = 0;
        while (std::getline(file, line)) {
            ++line_num;

            // Trim leading/trailing whitespace
            size_t start = line.find_first_not_of(" \t\r\n");
            if (start == std::string::npos) continue;          // empty line
            size_t end   = line.find_last_not_of(" \t\r\n");
            line = line.substr(start, end - start + 1);

            if (line.empty()) continue;
            if (line[0] == '#') continue;                       // comment
            // Skip header lines containing x/y/z
            
            // if (line_num == 1 &&
            //     (line.find("x") != std::string::npos ||
            //      line.find("X") != std::string::npos)) {
            //     ROS_INFO("Skipping CSV header: %s", line.c_str());
            //     continue;
            // }
            // 更严格的 header 检测：必须同时包含 x/y/z 才视为 header
            if (line_num == 1) {
                bool has_x = line.find("x") != std::string::npos ||
                            line.find("X") != std::string::npos;
                bool has_y = line.find("y") != std::string::npos ||
                            line.find("Y") != std::string::npos;
                bool has_z = line.find("z") != std::string::npos ||
                            line.find("Z") != std::string::npos;
                if (has_x && has_y && has_z) {
                    ROS_INFO("Skipping CSV header: %s", line.c_str());
                    continue;
                }
            }

            // Replace commas with spaces to unify parsing
            std::replace(line.begin(), line.end(), ',', ' ');

            Point3D p;
            std::istringstream iss(line);
            if (!(iss >> p.x >> p.y >> p.z)) {
                ROS_WARN("Line %lu: parse failed: %s", line_num, line.c_str());
                continue;
            }
            if (!std::isfinite(p.x) || !std::isfinite(p.y) || !std::isfinite(p.z)) {
                ROS_WARN("Line %lu: non-finite value, skipped", line_num);
                continue;
            }
            pts.push_back(p);
        }
        ROS_INFO("Loaded %lu raw waypoints from %s", pts.size(), path.c_str());
        return pts;
    }

    // 2. Deduplication   去重（防 NaN） , Catmull-Rom 公式中包含 d01 = (p0-p1).norm() 作为分母
    std::vector<Point3D> deduplicateWaypoints(const std::vector<Point3D>& pts) {
        if (pts.empty()) return pts;

        std::vector<Point3D> result;
        result.push_back(pts[0]);
        size_t removed = 0;
        for (size_t i = 1; i < pts.size(); ++i) {
            double dx = pts[i].x - result.back().x;
            double dy = pts[i].y - result.back().y;
            double dz = pts[i].z - result.back().z;
            double dist = std::sqrt(dx * dx + dy * dy + dz * dz);
            if (dist > dedup_threshold_) {
                result.push_back(pts[i]);
            } else {
                ++removed;
                ROS_WARN("Removed duplicate waypoint #%lu (dist=%.4f m)", i, dist);
            }
        }
        if (removed > 0) {
            ROS_INFO("Dedup: %lu -> %lu waypoints (%lu removed)",
                     pts.size(), result.size(), removed);
        }
        return result;
    }

    
    // ============================================================
    // 3. 边界点扩展（镜像外推）
    //    P_{-1} = 2*P_0 - P_1              (natural start tangent)   //   比 P_{-1} = P_0  ， 切线自然延伸
    //    P_n    = 2*P_{n-1} - P_{n-2}      (natural end tangent)     
    std::vector<Point3D> extendWaypoints(const std::vector<Point3D>& pts) {
        std::vector<Point3D> ext;
        if (pts.size() < 2) {
            ROS_ERROR("extendWaypoints needs >= 2 points");
            return ext;
        }
        ext.reserve(pts.size() + 2);

        Point3D v_start;
        v_start.x = 2.0 * pts.front().x - pts[1].x;
        v_start.y = 2.0 * pts.front().y - pts[1].y;
        v_start.z = 2.0 * pts.front().z - pts[1].z;
        ext.push_back(v_start);

        for (const auto& p : pts) ext.push_back(p);

        size_t n = pts.size();
        Point3D v_end;
        v_end.x = 2.0 * pts[n - 1].x - pts[n - 2].x;
        v_end.y = 2.0 * pts[n - 1].y - pts[n - 2].y;
        v_end.z = 2.0 * pts[n - 1].z - pts[n - 2].z;
        ext.push_back(v_end);

        return ext;
    }


    // ============================================================
    //  4.2 Centripetal Catmull-Rom (alpha = 0.5, Barry-Goldman)
    //  类型    参数化      a值    过冲      适用
    // Uniform	t = i	     0	  严重	  平滑曲线
    // Chordal	t = d	     1	  中等	  一般场景
    // Centripetal	t = √d	0.5	   无	  锐角转折
    Point3D calculateCatmullRomCentripetal(
        double t,
        const Point3D& p0, const Point3D& p1,
        const Point3D& p2, const Point3D& p3) 
    {

        //  计算弦长
        double d01 = (p0 - p1).norm();
        double d12 = (p1 - p2).norm();
        double d23 = (p2 - p3).norm();
        d01 = std::max(d01, 1e-9);
        d12 = std::max(d12, 1e-9);
        d23 = std::max(d23, 1e-9);

        // Centripetal 时间节点: t = Σ √d
        double t0 = 0.0;
        double t1 = std::pow(d01, 0.5);
        double t2 = t1 + std::pow(d12, 0.5);
        double t3 = t2 + std::pow(d23, 0.5);

        // Map input t in [0,1] to [t1, t2]  ; 输入 t∈[0,1] 映射 [t1, t2]
        double tt = t1 + t * (t2 - t1);

        // Lerp(a, b, t) = a + (b - a) * t
        auto lerp = [](const Point3D& a, const Point3D& b, double s)
        {
            return Point3D(
                a.x + s * (b.x - a.x),
                a.y + s * (b.y - a.y),
                a.z + s * (b.z - a.z));
        };

        // Barry-Goldman 金字塔插值 , 线性插值  
        Point3D A1 = lerp(p0, p1, (tt - t0) / (t1 - t0));
        Point3D A2 = lerp(p1, p2, (tt - t1) / (t2 - t1));
        Point3D A3 = lerp(p2, p3, (tt - t2) / (t3 - t2));

        Point3D B1 = lerp(A1, A2, (tt - t0) / (t2 - t0));
        Point3D B2 = lerp(A2, A3, (tt - t1) / (t3 - t1));

        Point3D C  = lerp(B1, B2, (tt - t1) / (t2 - t1));
        return C;
    }

    //  4.1 弧长积分（精确控制点间距） , 用 32 个采样点的 直线段 累加 近似曲线弧长 
    double computeArcLength(
        const Point3D& p0, const Point3D& p1,
        const Point3D& p2, const Point3D& p3,
        int samples = 32)     // 用于决定每段采样多少个点才能保证间距均匀
    {
        if (samples < 2) samples = 2;
        double length = 0.0;
        Point3D prev = calculateCatmullRomCentripetal(0.0, p0, p1, p2, p3);
        for (int i = 1; i <= samples; ++i) 
        {
            double t = static_cast<double>(i) / samples;
            Point3D cur = calculateCatmullRomCentripetal(t, p0, p1, p2, p3);  
            length += (cur - prev).norm();      // 累加小段距离
            prev = cur;
        }
        return length;
    }

    // 4.3  2D Menger curvature at p1 (xy plane)  ;   三点确定的圆的曲率（圆半径倒数）
    //      κ = 2 * |cross(v1, v2)| / (|v1| |v2| |v1-v2|)
    double computeMengerCurvature2D(
        const Point3D& p0, const Point3D& p1, const Point3D& p2) {
        double v1x = p1.x - p0.x, v1y = p1.y - p0.y;
        double v2x = p2.x - p1.x, v2y = p2.y - p1.y;
        double cross = std::abs(v1x * v2y - v1y * v2x);
        double a = std::sqrt(v1x * v1x + v1y * v1y);
        double b = std::sqrt(v2x * v2x + v2y * v2y);
        
        // 这实际上计算的是向量 v2 和 v1 之间的差值模长
        //double c = std::sqrt((v2x - v1x) * (v2x - v1x) +
                            //  (v2y - v1y) * (v2y - v1y));

        // 直接计算 p0 和 p2 之间的距离。将 c 的计算替换为
        double c = std::sqrt((p2.x - p0.x) * (p2.x - p0.x) + (p2.y - p0.y) * (p2.y - p0.y));

        if (a < 1e-9 || b < 1e-9 || c < 1e-9) return 0.0;
        return 2.0 * cross / (a * b * c);
    }

    // 4.4  速度自适应 :  坡度因子: 坡度越大速度越低  /  曲率因子: 曲率越大速度越低
    double computeVelocity(double slope, double curvature) {
        double slope_factor = 1.0 - 0.7 * std::min(std::abs(slope) / max_slope_, 1.0);
        double curve_factor = 1.0 / (1.0 + curvature_gain_ * std::abs(curvature));
        double v = max_velocity_ * slope_factor * curve_factor;
        return std::max(v, min_velocity_);
    }

    //  4. Main
    nav_msgs::Path generateSmoothPath(
        const std::vector<Point3D>& ext_pts,
        const std::vector<Point3D>& raw_pts,
        std::vector<PathMetadata>& metadata)
    {
        (void)raw_pts;  // reserved for future use

        nav_msgs::Path path_msg;
        path_msg.header.frame_id = frame_id_;
        path_msg.header.stamp    = ros::Time::now();

        size_t n_segments = ext_pts.size() - 3;
        size_t est_count  = n_segments * 60;
        path_msg.poses.reserve(est_count);
        metadata.reserve(est_count);

        // First pass: collect sampled points (no orientation yet)
        std::vector<Point3D> sampled_pts;
        std::vector<int>     sampled_seg;
        std::vector<double>  sampled_t;
        sampled_pts.reserve(est_count);
        sampled_seg.reserve(est_count);
        sampled_t.reserve(est_count);

        if (ext_pts.size() < 4) {                      
            ROS_ERROR("ext_pts too small (%lu), need >= 4", ext_pts.size());
            return path_msg;
        }

        // 第一遍: 采样密集点（无朝向）
        // Real segments go from i = 1 .. ext_pts.size() - 3 (inclusive)
        // ext_pts = [v_start, p0, p1, ..., p_{n-1}, v_end]
        for (size_t i = 1; i + 3 <= ext_pts.size() ; ++i)    // 跳过虚拟边界点    
        {
            const Point3D& p0 = ext_pts[i - 1];
            const Point3D& p1 = ext_pts[i];
            const Point3D& p2 = ext_pts[i + 1];
            const Point3D& p3 = ext_pts[i + 2];

            // 4.1 Arc-length-aware sampling
            double arc = computeArcLength(p0, p1, p2, p3, 32);
            int steps = std::max(5, static_cast<int>(arc / resolution_));
            if (steps < 2) steps = 2;

            int seg_idx = static_cast<int>(i) - 1;

            for (int step = 0; step <= steps; ++step) {
                double t = static_cast<double>(step) / steps;
                // Skip the last point of each segment (except final segment)
                // to avoid duplicate storage
                if (i < ext_pts.size() - 3 && step == steps) continue;

                Point3D pt = calculateCatmullRomCentripetal(t, p0, p1, p2, p3);
                sampled_pts.push_back(pt);
                sampled_seg.push_back(seg_idx);
                sampled_t.push_back(t);
            }
        }

        if (sampled_pts.empty()) {
            ROS_ERROR("No points sampled");
            return path_msg;
        }

        // 第二遍: 计算每个点的  yaw/pitch/curvature/velocity/arc_length
        double cumulative_arc = 0.0;
        for (size_t i = 0; i < sampled_pts.size(); ++i) {
            // ---- Central difference for derivatives ----
            Point3D prev_p, next_p;

            if (sampled_pts.size() == 1) {              
                prev_p = next_p = sampled_pts[0];
            } else if (i == 0) {
                prev_p = sampled_pts[0];
                next_p = sampled_pts[1];
            } else if (i == sampled_pts.size() - 1) {
                prev_p = sampled_pts[i - 1];
                next_p = sampled_pts[i];
            } else {
                prev_p = sampled_pts[i - 1];
                next_p = sampled_pts[i + 1];
            }
            double dx = next_p.x - prev_p.x;
            double dy = next_p.y - prev_p.y;
            double dz = next_p.z - prev_p.z;

            double yaw    = std::atan2(dy, dx);
            double horiz  = std::sqrt(dx * dx + dy * dy);
            double pitch  = std::atan2(dz, horiz);
            double slope  = std::abs(pitch);

            // ---- Menger curvature on three consecutive points ----
            Point3D p_left, p_mid, p_right;
            if (sampled_pts.size() < 3) {
                p_left = p_mid = p_right = sampled_pts[i];
            } else if (i == 0) {
                p_left  = sampled_pts[0];
                p_mid   = sampled_pts[0];
                p_right = sampled_pts[1];
            } else if (i == sampled_pts.size() - 1) {
                p_left  = sampled_pts[i - 1];
                p_mid   = sampled_pts[i];
                p_right = sampled_pts[i];
            } else {
                p_left  = sampled_pts[i - 1];
                p_mid   = sampled_pts[i];
                p_right = sampled_pts[i + 1];
            }

            // 4.2 三点Menger曲率
            double curvature = computeMengerCurvature2D(p_left, p_mid, p_right);

            // 4.3 自适应速度
            // ---- Velocity (preliminary) ----
            double v = computeVelocity(slope, curvature);

            // ---- Arc length ----
            if (i > 0) {
                cumulative_arc += (sampled_pts[i] - sampled_pts[i - 1]).norm();
            }

            // ---- Build PoseStamped (apply pitch + yaw) ----
            geometry_msgs::PoseStamped pose;
            pose.header = path_msg.header;
            pose.pose.position.x = sampled_pts[i].x;
            pose.pose.position.y = sampled_pts[i].y;
            pose.pose.position.z = sampled_pts[i].z;

            tf2::Quaternion q;
            q.setRPY(0.0, pitch, yaw);
            pose.pose.orientation.x = q.x();
            pose.pose.orientation.y = q.y();
            pose.pose.orientation.z = q.z();
            pose.pose.orientation.w = q.w();
            path_msg.poses.push_back(pose);

            // ---- Metadata ----
            PathMetadata md;
            md.curvature   = curvature;
            md.pitch       = pitch;
            md.slope       = slope;
            md.velocity    = v;
            md.segment_id  = sampled_seg[i];
            md.t_param     = sampled_t[i];
            md.arc_length  = cumulative_arc;
            metadata.push_back(md);
        }

        // 4.5 移动平均平滑速度
        smoothVelocityProfile(metadata);

        return path_msg;
    }

    // 4.5  速度平滑
    // 原始速度在坡度 / 曲率突变处会有跳变， 平滑后让机器狗加减速更柔和， 避免突变冲击
    void smoothVelocityProfile(std::vector<PathMetadata>& metadata) {
        if (metadata.empty()) return;

        int w = velocity_smoothing_window_;
        if (w < 1) w = 1;
        int half = w / 2;
        size_t n = metadata.size();

        std::vector<double> smoothed(n);
        for (size_t i = 0; i < n; ++i) {
            double sum = 0.0;
            int count = 0;
            for (int k = -half; k <= half; ++k) {
                int idx = static_cast<int>(i) + k;
                if (idx >= 0 && idx < static_cast<int>(n)) {
                    sum += metadata[idx].velocity;
                    ++count;
                }
            }
            smoothed[i] = (count > 0) ? (sum / count) : metadata[i].velocity;
            smoothed[i] = std::max(smoothed[i], min_velocity_);
            smoothed[i] = std::min(smoothed[i], max_velocity_);
        }

        for (size_t i = 0; i < n; ++i) {
            metadata[i].velocity = smoothed[i];
        }
    }


    // ============================================================
    //  5. pub
    //  /planned_3d_path  : 红色球体集合，标识原始航点位置，便于在 RViz 中检查选点是否合理
    void publishWaypointMarkers(const std::vector<Point3D>& pts) {
        if (pts.empty()) return;

        visualization_msgs::MarkerArray marker_array;

        // 1. 球体集合 Marker (使用 SPHERE_LIST，参数对齐单点设置)
        visualization_msgs::Marker sphere_list_marker;
        sphere_list_marker.header.frame_id = frame_id_;
        sphere_list_marker.header.stamp    = ros::Time::now();
        sphere_list_marker.ns = "waypoints";
        sphere_list_marker.id = 0;
        sphere_list_marker.action = visualization_msgs::Marker::ADD;
        sphere_list_marker.type = visualization_msgs::Marker::SPHERE_LIST;
        
        // 尺寸设为 0.2
        sphere_list_marker.scale.x = 0.2;
        sphere_list_marker.scale.y = 0.2;
        sphere_list_marker.scale.z = 0.2;
        sphere_list_marker.pose.orientation.w = 1.0;
        
        // 颜色设为红色
        sphere_list_marker.color.r = 1.0f;
        sphere_list_marker.color.g = 0.0f;
        sphere_list_marker.color.b = 0.0f;
        sphere_list_marker.color.a = 1.0f;
        sphere_list_marker.lifetime = ros::Duration(0); 

        for (const auto& p : pts) {
            geometry_msgs::Point pt;
            pt.x = p.x; pt.y = p.y; pt.z = p.z;
            sphere_list_marker.points.push_back(pt);
        }
        
        marker_array.markers.push_back(sphere_list_marker);

        // 2. 文本 Marker 集合 (为每个点生成悬浮数字)
        for (size_t i = 0; i < pts.size(); ++i) {
            visualization_msgs::Marker text_marker;
            text_marker.header.frame_id = frame_id_;
            text_marker.header.stamp    = ros::Time::now();
            text_marker.ns = "waypoints_text"; 
            text_marker.id = i + 1; // 避免 ID 冲突
            text_marker.action = visualization_msgs::Marker::ADD;
            text_marker.type = visualization_msgs::Marker::TEXT_VIEW_FACING;
            
            text_marker.pose.position.x = pts[i].x;
            text_marker.pose.position.y = pts[i].y;
            // 将文字高度在 Z 轴上抬高 0.6 米
            text_marker.pose.position.z = pts[i].z + 0.6; 
            text_marker.pose.orientation.w = 1.0;
            
            // 字体大小设为 0.4
            text_marker.scale.z = 0.4; 
            
            // 文字颜色同样设为红色
            text_marker.color.r = 1.0f; 
            text_marker.color.g = 0.0f; 
            text_marker.color.b = 0.0f; 
            text_marker.color.a = 1.0f;
            text_marker.lifetime = ros::Duration(0); 
            
            // 显示序号 (从 1 开始)
            text_marker.text = std::to_string(i + 1); 
            
            marker_array.markers.push_back(text_marker);
        }

        waypoint_marker_pub_.publish(marker_array);
    }

    //  /path_metadata : (Float32MultiArray) 
    //  每个轨迹点4个float ,  4 floats: [curvature, pitch, slope, velocity]
    void publishMetadata(const std::vector<PathMetadata>& metadata) {
        std_msgs::Float32MultiArray msg;
        msg.layout.dim.resize(2);
        msg.layout.dim[0].label  = "points";
        msg.layout.dim[0].size   = metadata.size();
        msg.layout.dim[0].stride = metadata.size() * 4;
        //msg.layout.dim[0].stride = 4 * sizeof(float);

        msg.layout.dim[1].label  = "fields";
        msg.layout.dim[1].size   = 4;
        msg.layout.dim[1].stride = 4;
        //msg.layout.dim[1].stride = metadata.size() ;
        //msg.layout.dim[1].stride = sizeof(float);
        
        msg.layout.data_offset   = 0;
        msg.data.reserve(metadata.size() * 4);

        for (const auto& md : metadata) {
            msg.data.push_back(static_cast<float>(md.curvature));
            msg.data.push_back(static_cast<float>(md.pitch));
            msg.data.push_back(static_cast<float>(md.slope));
            msg.data.push_back(static_cast<float>(md.velocity));
        }
        metadata_pub_.publish(msg);
    }

  
    // ============================================================
    //  service  用 Publish Point 工具点击地图,新航点会被 recorder 追加到 CSV ;   更新 ： rosservice call /catmull_rom/reload_path 
    bool handleReload(std_srvs::Trigger::Request&  req,
                     std_srvs::Trigger::Response& res) {
        (void)req;
        ROS_INFO("Reload requested, regenerating path...");
        try {
            run();
            res.success = true;
            res.message = "Path reloaded successfully";
        } catch (const std::exception& e) {
            res.success = false;
            res.message = std::string("Reload failed: ") + e.what();
            ROS_ERROR("Reload failed: %s", e.what());
        }
        return true;
    }
};

}  // namespace catmull_rom_path_generator




//  main
int main(int argc, char** argv) {
    ros::init(argc, argv, "catmull_rom_path_generator_node");
    ros::NodeHandle nh;
    ros::NodeHandle pnh("~");

    catmull_rom_path_generator::CatmullRomPathGenerator generator(nh, pnh);

    // Spin to keep alive and service /catmull_rom/reload_path
    ros::spin();
    return 0;
}
