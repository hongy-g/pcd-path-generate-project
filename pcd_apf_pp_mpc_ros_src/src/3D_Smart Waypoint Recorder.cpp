#include <ros/ros.h>
#include <geometry_msgs/PointStamped.h>
#include <sensor_msgs/PointCloud2.h>
#include <visualization_msgs/Marker.h>
#include <pcl_conversions/pcl_conversions.h>
#include <pcl/point_cloud.h>
#include <pcl/point_types.h>
#include <pcl/kdtree/kdtree_flann.h>
#include <pcl/filters/voxel_grid.h>
#include <pcl/filters/passthrough.h>
#include <pcl/features/normal_3d.h>
#include <pcl/filters/extract_indices.h>
#include <fstream>


#include <iomanip>   // std::fixed, std::setprecision
#include <cmath>     // std::isfinite



#include <pcl/io/pcd_io.h>
#include <std_msgs/String.h>
#include <sensor_msgs/PointCloud2.h>
#include <visualization_msgs/MarkerArray.h>
#include <geometry_msgs/PoseStamped.h>

// 通过引入 PCL 的三种滤波器：
// VoxelGrid (体素滤波)：对庞大的点云进行降采样，加快后续处理速度。
// PassThrough (直通滤波)：切除超出指定高度 Z 的天花板。
// NormalEstimation (法线估计滤波)：计算每个点的法向量，过滤掉垂直表面（墙壁），只保留法向量朝上（水平面、台阶踏板）的“可行走区域”。



class SmartWaypointRecorder {
public:
    SmartWaypointRecorder(ros::NodeHandle& nh, ros::NodeHandle& pnh) 
        : nh_(nh), cloud_ready_(false), point_count_(0) {
        
        pnh.param("file_path", file_path_, std::string("/tmp/stair_waypoints.csv"));
        pnh.param("leaf_size", leaf_size_, 0.05);
        pnh.param("z_max", z_max_, 4.0);
        pnh.param("z_min", z_min_, -0.5);
        pnh.param("normal_z_threshold", normal_z_thresh_, 0.7);

        // std::ofstream file(file_path_, std::ios::trunc);
        // file << "x,y,z\n";
        // file.close();

        // 新增:读取是否清空 CSV 的参数(默认 true 保持兼容)
        pnh.param("clear_on_start", clear_on_start_, true);
        if (clear_on_start_) {
            // 清空模式:trunc 并写入 header
            std::ofstream file(file_path_, std::ios::trunc);
            file << "x,y,z\n";
            file.close();
            point_count_ = 0;
            ROS_INFO("[Recorder] CSV cleared (trunc mode): %s", file_path_.c_str());
        } else {
            // 不清空模式:保留已有 CSV
            std::ifstream check(file_path_);
            if (check.good()) {
                check.close();
                // 统计现有航点数,续编号避免 RViz 中 Marker ID 冲突
                std::ifstream in(file_path_);
                std::string line;
                int data_lines = 0;
                bool first_line = true;
                while (std::getline(in, line)) {
                    if (line.empty()) continue;
                    if (line[0] == '#') continue;
                    if (first_line) {
                        first_line = false;
                        bool has_x = line.find("x") != std::string::npos ||
                                    line.find("X") != std::string::npos;
                        bool has_y = line.find("y") != std::string::npos ||
                                    line.find("Y") != std::string::npos;
                        bool has_z = line.find("z") != std::string::npos ||
                                    line.find("Z") != std::string::npos;
                        if (has_x && has_y && has_z) continue;
                    }
                    ++data_lines;
                }
                point_count_ = data_lines;
                ROS_INFO("[Recorder] CSV kept (existing %d waypoints): %s",
                        point_count_, file_path_.c_str());
            } else {
                check.close();
                // 文件不存在 → 创建新文件并写入 header
                std::ofstream file(file_path_, std::ios::out);
                file << "x,y,z\n";
                file.close();
                point_count_ = 0;
                ROS_INFO("[Recorder] CSV not exist, created new: %s", file_path_.c_str());
            }
        }


        // 修复：添加模板参数 <pcl::PointXYZ>
        walkable_cloud_.reset(new pcl::PointCloud<pcl::PointXYZ>());
        cloud_pcd.reset(new pcl::PointCloud<pcl::PointXYZ>());

        cloud_sub_ = nh_.subscribe("/global_cloud", 1, &SmartWaypointRecorder::cloudCallback, this);
        click_sub_ = nh_.subscribe("/clicked_point", 10, &SmartWaypointRecorder::clickCallback, this);
        click_sub_pcd = nh_.subscribe("/clicked_point_pcd", 10, &SmartWaypointRecorder::clickCallback_pcd, this);

        // 修复：advertise 必须显式指定消息类型
        voxel_cloud_pub_ = nh_.advertise<sensor_msgs::PointCloud2>("/voxel_map", 1, true); 
        filtered_cloud_pub_ = nh_.advertise<sensor_msgs::PointCloud2>("/walkable_map", 1, true);
        // marker_pub_ = nh_.advertise<visualization_msgs::Marker>("/snapped_waypoints", 10);
        // marker_pub_pcd = nh_.advertise<visualization_msgs::Marker>("/snapped_waypoints_pcd", 10);
        marker_pub_ = nh_.advertise<visualization_msgs::MarkerArray>("/snapped_waypoints", 10);
        marker_pub_pcd = nh_.advertise<visualization_msgs::MarkerArray>("/snapped_waypoints_pcd", 10);

        cloud_pub_ = nh_.advertise<sensor_msgs::PointCloud2>("/recorded_cloud", 1, true);

        pnh.param("pcd_path", pcd_path, std::string("/home/gao/ROS/new_dog/src/pcd_apf_pp_mpc_ros_src/map_points/building2_9.pcd"));
        pnh.param("cloud_frame", cloud_frame_, std::string("map"));

        if (!pcd_path.empty()) {
             ROS_INFO("[PCD] Auto-loading from parameter: %s", pcd_path.c_str());
             loadAndPublishPcd(pcd_path);
        }

        // 订阅 2D Nav Goal
        pnh.param("goal_topic", goal_topic_, std::string("/move_base_simple/goal"));
        goal_sub_ = nh_.subscribe(goal_topic_, 10, &SmartWaypointRecorder::goalCallback, this);

        // 注册 2D Nav Goal 的 Marker 发布者
        marker_pub_goal_ = nh_.advertise<visualization_msgs::MarkerArray>("/nav_goal_waypoints", 10);
    }

private:
    // 修复：添加模板参数 <pcl::PointXYZ>
    void processAndFilterCloud(pcl::PointCloud<pcl::PointXYZ>::Ptr raw_cloud, const std_msgs::Header& header) {
        ROS_INFO("Start filtering %lu points...", raw_cloud->points.size());

        pcl::PointCloud<pcl::PointXYZ>::Ptr voxel_cloud(new pcl::PointCloud<pcl::PointXYZ>());
        pcl::VoxelGrid<pcl::PointXYZ> vg;  // 修复：指定体素滤波器点类型
        vg.setInputCloud(raw_cloud);
        vg.setLeafSize(leaf_size_, leaf_size_, leaf_size_);
        vg.filter(*voxel_cloud);
        
        cloud_pcd = voxel_cloud;
        kdtree_pcd_.setInputCloud(cloud_pcd);

        sensor_msgs::PointCloud2 voxel_msg;
        pcl::toROSMsg(*voxel_cloud, voxel_msg);
        voxel_msg.header = header;
        voxel_cloud_pub_.publish(voxel_msg);

        pcl::PointCloud<pcl::PointXYZ>::Ptr z_filtered_cloud(new pcl::PointCloud<pcl::PointXYZ>());
        pcl::PassThrough<pcl::PointXYZ> pass;  // 修复：指定直通滤波器点类型
        pass.setInputCloud(voxel_cloud);
        pass.setFilterFieldName("z");
        pass.setFilterLimits(z_min_, z_max_);
        pass.filter(*z_filtered_cloud);

        // 修复：NormalEstimation 输入为 PointXYZ，输出为 Normal
        pcl::NormalEstimation<pcl::PointXYZ, pcl::Normal> ne;
        pcl::PointCloud<pcl::Normal>::Ptr normals(new pcl::PointCloud<pcl::Normal>());  // 修复：法向量云类型
        pcl::search::KdTree<pcl::PointXYZ>::Ptr tree(new pcl::search::KdTree<pcl::PointXYZ>());  // 修复：指定搜索树点类型
        ne.setSearchMethod(tree);
        ne.setInputCloud(z_filtered_cloud);
        ne.setKSearch(20); 
        ne.compute(*normals);

        pcl::PointIndices::Ptr walkable_indices(new pcl::PointIndices());
        for (size_t i = 0; i < normals->points.size(); ++i) {
            if (std::abs(normals->points[i].normal_z) > normal_z_thresh_) {
                walkable_indices->indices.push_back(i);
            }
        }

        pcl::ExtractIndices<pcl::PointXYZ> extract;  // 修复：指定索引提取器点类型
        extract.setInputCloud(z_filtered_cloud);
        extract.setIndices(walkable_indices);
        extract.setNegative(false);
        extract.filter(*walkable_cloud_);

        kdtree_.setInputCloud(walkable_cloud_);
        cloud_ready_ = true;

        sensor_msgs::PointCloud2 output_msg;
        pcl::toROSMsg(*walkable_cloud_, output_msg);
        output_msg.header = header;
        filtered_cloud_pub_.publish(output_msg);

        ROS_INFO("Filtering done! Walkable points: %lu.", walkable_cloud_->points.size());
    }

    void cloudCallback(const sensor_msgs::PointCloud2ConstPtr& msg) {
        if (cloud_ready_) return;

        pcl::PointCloud<pcl::PointXYZ>::Ptr raw_cloud(new pcl::PointCloud<pcl::PointXYZ>());
        pcl::fromROSMsg(*msg, *raw_cloud);
        processAndFilterCloud(raw_cloud, msg->header);
    }

    void clickCallback(const geometry_msgs::PointStampedConstPtr& msg) {
        if (!cloud_ready_) return;

        pcl::PointXYZ searchPoint;
        searchPoint.x = msg->point.x; searchPoint.y = msg->point.y; searchPoint.z = msg->point.z;

        // 修复：补全 vector 的模板参数 <int> 和 <float>
        std::vector<int> pointIdxNKNSearch(1);
        std::vector<float> pointNKNSquaredDistance(1);

        if (kdtree_.nearestKSearch(searchPoint, 1, pointIdxNKNSearch, pointNKNSquaredDistance) > 0) {
            pcl::PointXYZ snapped_p = walkable_cloud_->points[pointIdxNKNSearch[0]];
            savePointToFile(snapped_p);
            publishMarker(snapped_p.x, snapped_p.y, snapped_p.z);

        }
    }

    void clickCallback_pcd(const geometry_msgs::PointStampedConstPtr& msg) {
        if (!cloud_ready_) return;

        pcl::PointXYZ searchPoint;
        searchPoint.x = msg->point.x; searchPoint.y = msg->point.y; searchPoint.z = msg->point.z;

        // 修复：补全 vector 的模板参数 <int> 和 <float>
        std::vector<int> pointIdxNKNSearch(1);
        std::vector<float> pointNKNSquaredDistance(1);

        if (kdtree_pcd_.nearestKSearch(searchPoint, 1, pointIdxNKNSearch, pointNKNSquaredDistance) > 0) {
            pcl::PointXYZ snapped_p_pcd = cloud_pcd->points[pointIdxNKNSearch[0]];
            savePointToFile(snapped_p_pcd);
            publishMarker_pcd(snapped_p_pcd.x, snapped_p_pcd.y, snapped_p_pcd.z);
        }
    }

    void savePointToFile(const pcl::PointXYZ& pt) {
        std::ofstream file(file_path_, std::ios::app);
        if (file.is_open()) {
            file << pt.x << "," << pt.y << "," << pt.z << "\n";
            file.close();
            ROS_INFO("Point [%d] Saved: [%.3f, %.3f, %.3f]", point_count_++, pt.x, pt.y, pt.z);
        }
    }
    
    void publishMarker(double x, double y, double z) {
        visualization_msgs::Marker marker;
        visualization_msgs::MarkerArray marker_array;

        marker.header.frame_id = cloud_frame_;
        marker.header.stamp = ros::Time::now();
        marker.ns = "waypoints"; marker.id = point_count_;
        marker.type = visualization_msgs::Marker::SPHERE;
        marker.action = visualization_msgs::Marker::ADD;
        marker.pose.position.x = x; marker.pose.position.y = y; marker.pose.position.z = z;
        marker.pose.orientation.w = 1.0;
        marker.scale.x = 0.2; marker.scale.y = 0.2; marker.scale.z = 0.2;
        marker.color.r = 1.0f; marker.color.g = 0.0f; marker.color.b = 0.0f; marker.color.a = 1.0;
        // marker_pub_.publish(marker);
        marker_array.markers.push_back(marker);


        //  Marker 序号
        visualization_msgs::Marker marker_text;
        marker_text.header.frame_id = cloud_frame_;
        marker_text.header.stamp = ros::Time::now();
        marker_text.ns = "waypoints_text"; // 使用不同的命名空间(ns)，防止覆盖球体
        marker_text.id = point_count_;
        marker_text.type = visualization_msgs::Marker::TEXT_VIEW_FACING;
        marker_text.action = visualization_msgs::Marker::ADD;
        marker_text.pose.position.x = x; 
        marker_text.pose.position.y = y; 
        // 将文字高度在 Z 轴上抬高 0.2 米，悬浮在球体上方
        marker_text.pose.position.z = z + 0.6; 
        marker_text.pose.orientation.w = 1.0;
        marker_text.scale.z = 0.4;         // 字体大小
        marker_text.color.r = 1.0f; marker_text.color.g = 0.0f; marker_text.color.b = 0.0f; marker_text.color.a = 1.0;
        marker_text.text = std::to_string(point_count_); 
        marker_array.markers.push_back(marker_text);

        marker_pub_.publish(marker_array);
    }

    void publishMarker_pcd(double x, double y, double z) {
        visualization_msgs::Marker marker;
        marker.header.frame_id = cloud_frame_;
        marker.header.stamp = ros::Time::now();
        marker.ns = "waypoints_pcd"; marker.id = point_count_;
        marker.type = visualization_msgs::Marker::SPHERE;
        marker.action = visualization_msgs::Marker::ADD;
        marker.pose.position.x = x; marker.pose.position.y = y; marker.pose.position.z = z;
        marker.pose.orientation.w = 1.0;
        marker.scale.x = 0.15; marker.scale.y = 0.15; marker.scale.z = 0.15;
        marker.color.r = 0.0f; marker.color.g = 1.0f; marker.color.b = 0.0f; marker.color.a = 1.0;
        //marker_pub_pcd.publish(marker);

        // MarkerArray 发布
        visualization_msgs::MarkerArray marker_array;
        marker_array.markers.push_back(marker);
        marker_pub_pcd.publish(marker_array);
    }

    bool loadAndPublishPcd(const std::string& abs_path) {
        // 修复：添加模板参数 <pcl::PointXYZ>
        pcl::PointCloud<pcl::PointXYZ>::Ptr temp_cloud(new pcl::PointCloud<pcl::PointXYZ>());

        if (pcl::io::loadPCDFile<pcl::PointXYZ>(abs_path, *temp_cloud) == -1) {
            ROS_ERROR("[PCD] Failed to read PCD file: %s", abs_path.c_str());
            return false;
        }

        if (temp_cloud->empty()) return false;

        std_msgs::Header header;
        header.frame_id = cloud_frame_;
        header.stamp = ros::Time::now();

        sensor_msgs::PointCloud2 cloud_msg;
        pcl::toROSMsg(*temp_cloud, cloud_msg);
        cloud_msg.header = header;
        cloud_pub_.publish(cloud_msg);

        processAndFilterCloud(temp_cloud, header);
        return true;
    }

    // 2D Nav Goal 回调函数（不依赖点云就绪状态）
    void goalCallback(const geometry_msgs::PoseStampedConstPtr& msg) {
        double x = msg->pose.position.x;
        double y = msg->pose.position.y;
        double z = msg->pose.position.z;

        pcl::PointXYZ goal_pt(x, y, z);
        savePointToFile(goal_pt);          // 记录到 CSV
        publishGoalMarker(x, y, z);         // 发布 RViz 标记
    }

    void publishGoalMarker(double x, double y, double z) {
        visualization_msgs::Marker marker;
        visualization_msgs::MarkerArray marker_array;

        marker.header.frame_id = cloud_frame_;
        marker.header.stamp = ros::Time::now();
        marker.ns = "nav_goals"; 
        marker.id = point_count_;
        marker.type = visualization_msgs::Marker::SPHERE;
        marker.action = visualization_msgs::Marker::ADD;
        marker.pose.position.x = x; marker.pose.position.y = y; marker.pose.position.z = z;
        marker.pose.orientation.w = 1.0;
        marker.scale.x = 0.2; marker.scale.y = 0.2; marker.scale.z = 0.2;
        marker.color.r = 1.0f; marker.color.g = 0.5f; marker.color.b = 0.2f; marker.color.a = 1.0; // 蓝色
        marker_array.markers.push_back(marker);

        visualization_msgs::Marker marker_text;
        marker_text.header.frame_id = cloud_frame_;
        marker_text.header.stamp = ros::Time::now();
        marker_text.ns = "nav_goals_text"; 
        marker_text.id = point_count_;
        marker_text.type = visualization_msgs::Marker::TEXT_VIEW_FACING;
        marker_text.action = visualization_msgs::Marker::ADD;
        marker_text.pose.position.x = x; 
        marker_text.pose.position.y = y; 
        marker_text.pose.position.z = z + 0.6; 
        marker_text.pose.orientation.w = 1.0;
        marker_text.scale.z = 0.4;         
        marker_text.color.r = 1.0f; marker_text.color.g = 0.5f; marker_text.color.b = 0.2f; marker_text.color.a = 1.0;
        marker_text.text = "G" + std::to_string(point_count_); // 格式如 G1, G2...
        marker_array.markers.push_back(marker_text);

        marker_pub_goal_.publish(marker_array);
    }


    ros::NodeHandle nh_;
    ros::Subscriber cloud_sub_, click_sub_, click_sub_pcd;
    ros::Publisher marker_pub_, marker_pub_pcd, filtered_cloud_pub_, voxel_cloud_pub_, cloud_pub_;
    
    std::string file_path_;
    double leaf_size_, z_max_, z_min_, normal_z_thresh_;
    
    // 修复：类成员变量也必须带上模板参数
    pcl::PointCloud<pcl::PointXYZ>::Ptr walkable_cloud_, cloud_pcd;
    pcl::KdTreeFLANN<pcl::PointXYZ> kdtree_;
    pcl::KdTreeFLANN<pcl::PointXYZ> kdtree_pcd_; 
    
    bool cloud_ready_;
    int point_count_;

    std::string pcd_path;
    std::string cloud_frame_ = "map";

    bool clear_on_start_;   // 新增:是否在启动时清理 CSV

    ros::Subscriber goal_sub_;
    ros::Publisher marker_pub_goal_;
    std::string goal_topic_;
};




int main(int argc, char** argv) {
    ros::init(argc, argv, "smart_waypoint_recorder");
    ros::NodeHandle nh;
    ros::NodeHandle pnh("~");
    SmartWaypointRecorder recorder(nh, pnh);
    ros::spin();
    return 0;
}