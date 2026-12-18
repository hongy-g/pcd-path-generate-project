#include <ros/ros.h>
#include <nav_msgs/Path.h>
#include <nav_msgs/Odometry.h>
#include <geometry_msgs/Twist.h>
#include <geometry_msgs/Vector3.h>
#include <geometry_msgs/PoseStamped.h>
#include <std_msgs/Float32MultiArray.h>
#include <octomap_msgs/Octomap.h>
#include <octomap_msgs/conversions.h>
#include <octomap/octomap.h>
#include <tf2/LinearMath/Quaternion.h>
#include <tf2/LinearMath/Matrix3x3.h>

#include <algorithm>
#include <atomic>
#include <cmath>
#include <mutex>
#include <random>
#include <unordered_map>
#include <vector>


// 新增
#include <std_msgs/Int8.h>    // 步态模式消息



namespace stair_navigation {

class SafePurePursuitTracker {
public:
    SafePurePursuitTracker(ros::NodeHandle& nh, ros::NodeHandle& pnh)
        : pnh_(pnh), octree_(nullptr), current_path_idx_(0),
          path_received_(false), octomap_received_(false),
          odom_received_(false), goal_reached_(false),
          last_jitter_t_(0.0), path_version_(0) {

        // ---------- Core params ----------
        pnh_.param<double>("lookahead_distance",          lookahead_dist_,         0.5);     // 前视距离 
        pnh_.param<double>("safe_radius",                 safe_radius_,            0.4);     // 避障斥力作用半径 (m)
        pnh_.param<double>("obstacle_check_distance",     obs_check_dist_,         0.8);     // 前方障碍检查距离 (m)
        pnh_.param<double>("obstacle_check_height_min",   obs_check_h_min_,        0.10);    // 障碍最低高度 (m, 相对底盘)
        pnh_.param<double>("obstacle_check_height_max",   obs_check_h_max_,        1.00);
        pnh_.param<double>("step_height_tolerance",       step_height_tol_,        0.20);    // 台阶高度容差 (m), 低于此值视为台阶
        pnh_.param<double>("k_att",                       k_att_,                  1.0);     // 引力增益
        pnh_.param<double>("k_rep",                       k_rep_,                  0.05);    // 斥力增益
        pnh_.param<double>("k_wall",                      k_wall_,                 3.0);     // 虚拟墙恢复力增益
        pnh_.param<double>("max_allowed_deviation",       max_deviation_,          0.25);    // 最大允许偏差
        pnh_.param<double>("virtual_wall_activate_ratio", vw_activate_ratio_,      0.8);     // 80% 偏离时开始介入虚拟墙
        pnh_.param<double>("default_velocity",            default_velocity_,       0.15);
        pnh_.param<double>("min_velocity",                min_velocity_,           0.05);
        pnh_.param<double>("max_angular_vel",             max_angular_vel_,        0.40);
        pnh_.param<double>("goal_tolerance",              goal_tolerance_,         0.10);
        pnh_.param<double>("control_rate",                control_rate_,           50.0);     //  1/50  // 50Hz
        pnh_.param<bool>  ("use_path_metadata_velocity",  use_metadata_vel_,       true);     // 使用上游 metadata 中的速度
        pnh_.param<bool>  ("apf_jitter_enabled",          apf_jitter_enabled_,     true);     // 启用 APF 局部极小值扰动
        pnh_.param<double>("apf_jitter_magnitude",        apf_jitter_mag_,         0.10);     // 扰动幅度

        // [Bug #16 fix] Cap on repulsive force magnitude
        pnh_.param<double>("max_repulsive_force",         max_rep_force_,          5.0);

        // [Bug #19 fix] Configurable octomap requirement
        pnh_.param<bool>  ("require_octomap",             require_octomap_,        true);

        // [Bug #22 fix] APF jitter rate limiting
        pnh_.param<double>("apf_jitter_min_interval",    apf_jitter_min_interval_, 1.0);

        // ---------- Dynamic lookahead ----------
        pnh_.param<bool>  ("dynamic_lookahead_enabled",   dyn_lookahead_en_,       true);
        pnh_.param<double>("lookahead_kv",                lookahead_kv_,           0.5);     // 速度增益 (m·s/m)
        pnh_.param<double>("lookahead_kc",                lookahead_kc_,           0.10);    // 曲率增益 (m·rad)
        pnh_.param<double>("lookahead_kd",                lookahead_kd_,           0.30);    // 危险度增益 (m)
        pnh_.param<double>("lookahead_min",               lookahead_min_,          0.20);
        pnh_.param<double>("lookahead_max",               lookahead_max_,          1.20);

        // ---------- Octomap decay ----------
        pnh_.param<bool>  ("decay_enabled",               decay_en_,               true);
        pnh_.param<double>("decay_tau",                   decay_tau_,              30.0);     // 衰减时间常数
        pnh_.param<double>("sensor_range",                sensor_range_,           5.0);      // 假设的传感器有效范围 (m)
        pnh_.param<double>("decay_cleanup_period",        decay_cleanup_period_,   5.0);      // GC 间隔 (s)
        pnh_.param<double>("decay_min_weight",            decay_min_weight_,       0.05);     // 低于此权重则忽略障碍
        last_decay_cleanup_t_ = 0.0;

        // 新增 ： 步态模式控制参数
        pnh_.param<bool>("gait_schedule_enabled", gait_schedule_enabled_, true);
        pnh_.param<double>("gait_slope_threshold_trot_crawl",   // trot → crawl 阈值
                           gait_slope_th1_, 0.15);   // ~8.5°
        pnh_.param<double>("gait_slope_threshold_crawl_stair",   // crawl → stair 阈值
                           gait_slope_th2_, 0.35);   // ~20°
        pnh_.param<double>("gait_hysteresis",                    // 滞回防抖
                           gait_hysteresis_, 0.05);   // ~3°


        rng_.seed(std::random_device{}());

        // ---------- Subscribers ----------
        odom_sub_     = nh.subscribe("/Odometry",         10, &SafePurePursuitTracker::odomCb,     this);
        path_sub_     = nh.subscribe("/planned_3d_path",  1,  &SafePurePursuitTracker::pathCb,     this);    // 上游 Path Generator 生成的 3D 轨迹
        octomap_sub_  = nh.subscribe("/octomap_binary",   1,  &SafePurePursuitTracker::octomapCb,  this);
        metadata_sub_ = nh.subscribe("/path_metadata",    1,  &SafePurePursuitTracker::metadataCb, this);

        // ---------- Publishers ----------
        cmd_pub_     = nh.advertise<geometry_msgs::Twist>("/cmd_vel",          10);
        posture_pub_ = nh.advertise<geometry_msgs::Vector3>("/dog_posture_cmd", 10);    // 姿态指令（roll, pitch, 目标高度）
        gait_pub_    = nh.advertise<std_msgs::Int8>("/dog_gait_mode", 10);  // [步态调度]

        timer_ = nh.createTimer(ros::Duration(1.0 / control_rate_),           // // 50Hz = 20ms
                                &SafePurePursuitTracker::controlLoop, this);

        // 
        // ROS_INFO("========================================");
        // ROS_INFO("SafePurePursuitTracker ready (round-3 fixes)");
        // ROS_INFO("  control_rate      : %.1f Hz", control_rate_);
        // ROS_INFO("  lookahead L0      : %.2f m (dynamic=%s)",
        //          lookahead_dist_, dyn_lookahead_en_ ? "on" : "off");
        // ROS_INFO("  safe_radius       : %.2f m",  safe_radius_);
        // ROS_INFO("  default_velocity  : %.2f m/s", default_velocity_);
        // ROS_INFO("  decay             : %s (tau=%.1fs)",
        //          decay_en_ ? "on" : "off", decay_tau_);
        // ROS_INFO("  require_octomap   : %s", require_octomap_ ? "true" : "false");
        // ROS_INFO("  max_rep_force     : %.2f", max_rep_force_);
        // ROS_INFO("  jitter interval   : %.2f s", apf_jitter_min_interval_);
        // ROS_INFO("========================================");
    }

    ~SafePurePursuitTracker() {
        std::lock_guard<std::mutex> lock(octree_mutex_);
        if (octree_) { delete octree_; octree_ = nullptr; }
    }


private:
    // ============================================================
    //  接收新路径
    void pathCb(const nav_msgs::Path::ConstPtr& msg) {
        std::lock_guard<std::mutex> l(path_mutex_);
        path_ = *msg;
        path_received_ = true;
       
        current_path_idx_.store(0);    // 将当前跟踪的路径点索引重置为 0
        path_version_.fetch_add(1);    // 将路径的版本号加 1
        goal_reached_ = false;
        last_goal_path_version_ = path_version_.load();    // 记录当前到达目标点时 所 对应的路径
        // ROS_INFO("Path received: %lu poses (v%lu)",
        //          path_.poses.size(), path_version_.load());
    }

    //  接收路径元数据   /   每 4 个 float 对应路径中的一个点
    void metadataCb(const std_msgs::Float32MultiArray::ConstPtr& msg) {
        std::lock_guard<std::mutex> l(metadata_mutex_);
        metadata_ = msg->data;
    }

    //  Octomap 回调函数  /   接收 Octomap 地图信息
    void octomapCb(const octomap_msgs::Octomap::ConstPtr& msg) {
        // Phase 1: deserialize WITHOUT holding octree_mutex_
        // 将收到的 ROS 消息（二进制流）转换成 OctoTree 的 C++ 对象。
        octomap::OcTree* new_tree = dynamic_cast<octomap::OcTree*>(octomap_msgs::msgToMap(*msg));
        if (!new_tree) {
            ROS_ERROR("Failed to deserialize Octomap");
            return;
        }

        // 更新观测时间
        geometry_msgs::Pose pose_snapshot;
        {
            std::lock_guard<std::mutex> ol(odom_mutex_);
            pose_snapshot = current_pose_;
        }

        // Phase 2: update observation times using NEW tree (no octree_mutex_ held)
        // 根据机器人当前位置，更新 观测
        if (decay_en_) {
            updateObservationTimes(new_tree,
                                    pose_snapshot.position.x,
                                    pose_snapshot.position.y,
                                    pose_snapshot.position.z);
        }

        // Phase 3: 将新树的指针赋给全局/成员变量 octree_ ， 并保存旧树的指针到old_tree
        octomap::OcTree* old_tree = nullptr;
        {
            std::lock_guard<std::mutex> l(octree_mutex_);
            old_tree = octree_;
            octree_ = new_tree;
        }

        // Phase 4: 释放旧地图
        if (old_tree) {
            delete old_tree;
        }
        octomap_received_ = true;
    }

    void odomCb(const nav_msgs::Odometry::ConstPtr& msg) {
        std::lock_guard<std::mutex> l(odom_mutex_);
        current_pose_ = msg->pose.pose;
        odom_received_ = true;
    }


    // ============================================================
    //  Control loop
    void controlLoop(const ros::TimerEvent&) {
        // [Bug #17 fix] Serialize controlLoop via try_lock
        // 如果上一个周期的 还没执行完（比如卡在复杂的计算里），本次执行直接放弃
        std::unique_lock<std::mutex> ctrl_lock(control_loop_mutex_, std::try_to_lock);
        if (!ctrl_lock.owns_lock()) {
            ROS_WARN_THROTTLE(5.0, "controlLoop skipped (previous still running)");
            return;
        }

        // 1. 前置检查 : 在 没有 收到路径、里程计或必需的八叉树地图前，发送零速度指令（刹车）。
        if (!path_received_ || !odom_received_ ||
            (require_octomap_ && !octomap_received_)) {
            ROS_WARN_THROTTLE(2.0,
                "Waiting for inputs (path=%d, odom=%d, octomap=%d)...",
                (int)path_received_.load(), (int)odom_received_.load(),
                (int)octomap_received_.load());
            publishZero();
            return;
        }

        // 2. 状态快照与坐标系校验
        geometry_msgs::Pose pose;
        nav_msgs::Path path;
        std::vector<float> metadata;
        size_t current_path_version;
        {
            std::lock_guard<std::mutex> l(odom_mutex_); 
            pose = current_pose_;
        }
        {
            std::lock_guard<std::mutex> l(path_mutex_);
            path = path_;
            current_path_version = path_version_.load();
        }
        {
            std::lock_guard<std::mutex> l(metadata_mutex_);
             metadata = metadata_;
        }
        if (path.poses.empty()) { publishZero(); return; }

        // 四元数校验
        tf2::Quaternion q(pose.orientation.x, pose.orientation.y,
                          pose.orientation.z, pose.orientation.w);
        double qnorm = std::sqrt(q.x()*q.x() + q.y()*q.y() +
                                 q.z()*q.z() + q.w()*q.w());
        if (std::abs(qnorm - 1.0) > 0.05) {
            ROS_WARN_THROTTLE(2.0,
                "Invalid quaternion (norm=%.3f), zero velocity", qnorm);
            publishZero();
            return;
        }
        q.normalize();
        tf2::Matrix3x3 m(q);
        double roll, pitch, current_yaw;
        m.getRPY(roll, pitch, current_yaw);
        if (!std::isfinite(current_yaw)) {
            ROS_WARN_THROTTLE(2.0, "NaN in current_yaw, skipping");
            publishZero();
            return;
        }

        // 3. 路径跟踪 与 终点逻辑
        double cx = pose.position.x, cy = pose.position.y, cz = pose.position.z;
        updatePathIndex(path, cx, cy);


        // 新增 ： 适配 坑洼路面 滚转角
        // [Roll Tracking] 用路径前后点估计路面横滚角
        // 思路: 取当前路径点的前后邻居, 用前后向量的横向分量与高度差计算 roll
        double current_roll = 0.0;
        size_t cur_idx_for_roll = current_path_idx_.load();
        if (cur_idx_for_roll >= 1 && cur_idx_for_roll + 1 < path.poses.size()) {
            // 当前点的前后邻居 (3 个点)
            const auto& p_prev = path.poses[cur_idx_for_roll - 1].pose.position;
            const auto& p_next = path.poses[cur_idx_for_roll + 1].pose.position;
            
            // 计算切向方向 (前后点连线, 投影到 XY 平面)
            double tan_dx = p_next.x - p_prev.x;
            double tan_dy = p_next.y - p_prev.y;
            double tan_horiz = std::sqrt(tan_dx*tan_dx + tan_dy*tan_dy);
            
            if (tan_horiz > 1e-3) {
                // 切向单位向量 (XY 平面)
                double tx = tan_dx / tan_horiz;
                double ty = tan_dy / tan_horiz;
                
                // 法向量 (垂直于切向, 在 XY 平面内): (-ty, tx, 0)
                // 用前后点在中轴面上的高度差近似 roll
                // 取左右两侧虚拟采样点 (在机器人局部 y 方向偏移 ±0.15m)
                double sample_offset = 0.15;  // 15cm 横向采样
                // 沿法向方向取两侧虚拟点
                double left_x  = cx + (-ty) * sample_offset;
                double left_y  = cy + ( tx) * sample_offset;
                double right_x = cx - (-ty) * sample_offset;
                double right_y = cy - ( tx) * sample_offset;
                
                // 在 Octomap 中查询两侧地面高度 (近似)
                double z_left  = cz, z_right = cz;
                {
                    std::lock_guard<std::mutex> l(octree_mutex_);
                    if (octree_) {
                        // 查询左侧最近占据体素的高度 (向下探测)
                        octomap::point3d min_l(left_x - 0.1, left_y - 0.1, cz - 0.5);
                        octomap::point3d max_l(left_x + 0.1, left_y + 0.1, cz + 0.1);
                        for (auto it = octree_->begin_leafs_bbx(min_l, max_l);
                             it != octree_->end_leafs_bbx(); ++it) {
                            if (octree_->isNodeOccupied(*it)) {
                                z_left = it.getZ();
                                break;
                            }
                        }
                        // 查询右侧
                        octomap::point3d min_r(right_x - 0.1, right_y - 0.1, cz - 0.5);
                        octomap::point3d max_r(right_x + 0.1, right_y + 0.1, cz + 0.1);
                        for (auto it = octree_->begin_leafs_bbx(min_r, max_r);
                             it != octree_->end_leafs_bbx(); ++it) {
                            if (octree_->isNodeOccupied(*it)) {
                                z_right = it.getZ();
                                break;
                            }
                        }
                    }
                }
                
                // roll = atan2(左右高度差, 横向距离)
                current_roll = std::atan2(z_left - z_right, 2.0 * sample_offset);
                // 限幅, 防止异常值 (±20°)
                current_roll = std::max(-0.35, std::min(0.35, current_roll));
            }
        }
        

        // 到达目标点后，只要没有收到新的路径，就强制让机器人停在原地。
        bool goal_reached_snapshot = goal_reached_;
        size_t last_goal_version = last_goal_path_version_;
        if (goal_reached_snapshot &&
            current_path_version == last_goal_version) {
            // Still on same path, stay at goal
            publishZero();
            publishNeutralPosture(cz);
            return;
        }

        if (isGoalReached(path, cx, cy, cz)) {
            if (!goal_reached_) {
                ROS_INFO("Goal reached! Stopping (will stay until path changes).");
                goal_reached_ = true;
                last_goal_path_version_ = current_path_version;
            }
            // [Bug #21 fix] Publish neutral posture
            publishZero();
            
            //publishNeutralPosture(cz);
            // 正确：使用路径最后一点的地面高度
            publishNeutralPosture(path.poses.back().pose.position.z);
            return;
        }
        goal_reached_ = false;

        size_t cur_idx = current_path_idx_.load();
        if (cur_idx >= path.poses.size()) {
            cur_idx = 0;
            current_path_idx_.store(0);
        }

        // 4. 环境感知与人工势场 (APF)   
        // “F_wall_x/yF_wall_x/y：将机器人推回路径中心线的虚拟弹力 ;   danger：危险系数（通常在 0~1 之间）。 偏离越远，danger 越大
        double F_wall_x = 0.0, F_wall_y = 0.0, danger = 0.0;
        computeVirtualWall(path, cx, cy, cur_idx, F_wall_x, F_wall_y, danger);   // 计算虚拟墙

        // Metadata  元数据提取
        bool has_metadata = !metadata.empty() &&
                            cur_idx * 4 + 3 < metadata.size();
        double curv = 0.0, v_est = default_velocity_;
        if (has_metadata) {
            curv = static_cast<double>(metadata[cur_idx * 4]);          // 曲率
            v_est = static_cast<double>(metadata[cur_idx * 4 + 3]);     // 建议速度
        }

        // 动态前视距离 Dynamic lookahead   
        // Ld = L0 + kv·v - kc·|κ| - kd·danger       // danger 越大（偏离路径/靠近墙），前视距离 Ld  越小
        double Ld = computeDynamicLookahead(v_est, curv, danger);
        int target_idx = findLookaheadPoint(path, cx, cy, Ld, cur_idx);
        double tx = path.poses[target_idx].pose.position.x;
        double ty = path.poses[target_idx].pose.position.y;
        double tz = path.poses[target_idx].pose.position.z;

        
        // 引力计算
        double F_att_x = tx - cx, F_att_y = ty - cy;
        double att_norm = std::sqrt(F_att_x*F_att_x + F_att_y*F_att_y);    // 模长
        if (att_norm > 1e-6) {
            F_att_x = k_att_ * F_att_x / att_norm;
            F_att_y = k_att_ * F_att_y / att_norm;
        } else {
            F_att_x = F_att_y = 0.0;
        }

        // 斥力计算 与 高度修正  Repulsive force (clamped)
        double F_rep_x = 0.0, F_rep_y = 0.0;
        {
            std::lock_guard<std::mutex> l(octree_mutex_);
            if (octree_) {
                //computeRepulsiveForce(octree_, cx, cy, cz, current_yaw, F_rep_x, F_rep_y);
               
                double current_path_z = path.poses[cur_idx].pose.position.z;
                computeRepulsiveForce(octree_, cx, cy, cz, current_path_z, current_yaw, F_rep_x, F_rep_y);
            }
        }
        
        // 当机器人极其靠近障碍物时，传统 APF 斥力会趋于无穷大，导致机器人疯狂后退或原地打转。
        // 这里将斥力限制在最大值 max_rep_force_ 以内
        double rep_mag = std::sqrt(F_rep_x*F_rep_x + F_rep_y*F_rep_y);
        if (rep_mag > max_rep_force_ && rep_mag > 1e-6) {
            double scale = max_rep_force_ / rep_mag;
            F_rep_x *= scale;
            F_rep_y *= scale;
        }

        // 危险时 : 压制 斥力 
        double rep_scale = 1.0 - danger;
        F_rep_x *= rep_scale; 
        F_rep_y *= rep_scale;

        // 合力 
        double F_total_x = F_att_x + F_rep_x + F_wall_x;
        double F_total_y = F_att_y + F_rep_y + F_wall_y;

        // APF 抖动
        // [Bug #22 fix] APF jitter rate-limited  APF 局部极小值问题
        if (apf_jitter_enabled_ && att_norm > 1e-6) {
            double F_norm = std::sqrt(F_total_x*F_total_x + F_total_y*F_total_y);
            if (F_norm < 0.3 * k_att_)          //  APF 局部极小值问题  :  合力小于引力的 30% → 卡住了
            { 
                double now_sec = ros::Time::now().toSec();
                if (now_sec - last_jitter_t_ > apf_jitter_min_interval_) {
                    last_jitter_t_ = now_sec;
                    int sign;
                    {
                        std::lock_guard<std::mutex> l(rng_mutex_);
                        std::uniform_real_distribution<double> dist(-1.0, 1.0);
                        sign = (dist(rng_) > 0) ? 1 : -1;
                    }
                    // 切向扰动 (垂直于引力方向) ,  加随机切向扰动 → 机器人绕过障碍
                    F_total_x += sign * (-F_att_y) * apf_jitter_mag_;
                    F_total_y += sign * ( F_att_x) * apf_jitter_mag_;
                }
            }
        }

        // 5：混合控制 (Pure Pursuit + APF)
        // Transform target point (tx,ty) to body frame
        double dx_target = tx - cx;
        double dy_target = ty - cy;
        double local_target_x =  cos(current_yaw) * dx_target + sin(current_yaw) * dy_target;
        double local_target_y = -sin(current_yaw) * dx_target + cos(current_yaw) * dy_target;

        // Use APF force to MODIFY the target direction (blend approach)
        // F_total adds a "virtual force" that shifts the effective target
        // double eff_x = local_target_x + F_total_x;
        // double eff_y = local_target_y + F_total_y;

        // 正确修改：
        // 1) 将全局坐标系下的 APF 合力 (F_total) 转换到局部机体坐标系
        double local_F_x =  cos(current_yaw) * F_total_x + sin(current_yaw) * F_total_y;
        double local_F_y = -sin(current_yaw) * F_total_x + cos(current_yaw) * F_total_y;

        // 2) 使用统一的局部坐标系向量进行修正
        double eff_x = local_target_x + local_F_x;
        double eff_y = local_target_y + local_F_y;


        // 6： 速度计算与指令发布
        // [Bug #18 fix] Velocity clamped to [min_velocity_, default_velocity_]
        // 基础线速度计算与元数据限速
        double v_x = default_velocity_;
        if (use_metadata_vel_ && has_metadata) {
            v_x = static_cast<double>(metadata[cur_idx * 4 + 3]);
            v_x = std::max(min_velocity_, std::min(v_x, default_velocity_));
        }
        
        // 危险系数降速
        // Apply danger scaling but ensure v_x stays >= min_velocity_
        double danger_cap = default_velocity_ * (1.0 - 0.7 * danger);    // 根据机器人偏离路径的程度（danger 越大越危险），进一步压低行驶速度
        v_x = std::max(min_velocity_, std::min(v_x, danger_cap));

        // Pure Pursuit: ω = 2v·y / L²  纯追踪 - 角速度计算
        geometry_msgs::Twist cmd;
        double Ld2 = eff_x * eff_x + eff_y * eff_y;
        cmd.angular.z = (Ld2 > 1e-4) ? (2.0 * v_x * eff_y) / Ld2 : 0.0;
        cmd.angular.z = std::max(-max_angular_vel_, std::min(max_angular_vel_, cmd.angular.z));
        cmd.linear.x = v_x;

        // 高度 (lookahead-based pitch, current-point height) 
        geometry_msgs::Vector3 posture;
        double dz_t = tz - cz;                 // 前瞻点与当前机体的高度差 
        double horiz = std::sqrt(dx_target*dx_target + dy_target*dy_target);  // 前瞻点 与 当前机体的水平距离
        posture.x = current_roll;                                             // ✅ 改为 roll 跟踪                                                      // 
        posture.y = (horiz > 1e-3) ? std::atan2(dz_t, horiz) : 0.0;           // 如果前瞻点在坡上（dz_t > 0），机器人会提前抬头； 如果在下坡（dz_t < 0），会提前低头
        posture.z = path.poses[cur_idx].pose.position.z;                      // 直接跟随的 Z 轴坐标。 机器人根据全局路径规划的地面高程，调整自己的站立高度
 
        cmd_pub_.publish(cmd);
        posture_pub_.publish(posture);


        // 新增 ： [步态调度] 根据当前坡度切换步态
        if (gait_schedule_enabled_) {
            double slope_abs = std::abs(std::atan2(dz_t, horiz));  // 当前坡度
            int new_gait = determineGaitMode(slope_abs);
            
            if (new_gait != last_gait_mode_) {
                ROS_INFO("Gait switch: %d → %d (slope=%.2f deg)",
                         last_gait_mode_, new_gait, slope_abs * 180.0 / M_PI);
                {
                    std::lock_guard<std::mutex> l(gait_mutex_);
                    last_gait_mode_ = new_gait;
                }
            }
            publishGaitMode(last_gait_mode_);
        }


        // 7. Debug  调试输出
        if (ros::Time::now().toSec() - last_debug_t_ > 1.0) {
            last_debug_t_ = ros::Time::now().toSec();
            size_t oc = 0;
            { 
                std::lock_guard<std::mutex> l(observation_mutex_); 
                oc = observation_times_.size(); 
            }
            // ROS_INFO("idx=%lu/%lu tgt=%d v=%.2f w=%.2f Ld=%.2f dgr=%.2f k=%.2f obs=%zu",
            //          cur_idx, path.poses.size(),
            //          target_idx, v_x, cmd.angular.z, Ld, danger, curv, oc);

            ROS_INFO("idx=%lu/%lu tgt=%d v=%.2f w=%.2f Ld=%.2f dgr=%.2f k=%.2f obs=%zu roll=%.2f gait=%d",
                     cur_idx, path.poses.size(),
                     target_idx, v_x, cmd.angular.z, Ld, danger, curv, oc,
                     current_roll, last_gait_mode_);
        }
    }

   
    // ============================================================
    // 3.1 滑窗最近点搜索      在 [cur-10, cur+50] 窗口内搜索最近点，
    void updatePathIndex(const nav_msgs::Path& path, double cx, double cy) {
        const size_t back_w = 10, fwd_w = 50;
        size_t cur = current_path_idx_.load();
        if (cur >= path.poses.size()) cur = 0;
        size_t s = (cur > back_w) ? cur - back_w : 0;
        size_t e = std::min(cur + fwd_w, path.poses.size());

        double min_d = 1e9;
        size_t min_i = std::min(cur, path.poses.size() - 1);
        for (size_t i = s; i < e; ++i) {
            double dx = path.poses[i].pose.position.x - cx;
            double dy = path.poses[i].pose.position.y - cy;
            double d2 = dx*dx + dy*dy;
            if (d2 < min_d) { min_d = d2; min_i = i; }
        }
        current_path_idx_.store(min_i);
    }

    // 3.3 是否到达目标点 ( x , y )
    bool isGoalReached(const nav_msgs::Path& path,
                       double cx, double cy, double cz) {
        if (path.poses.empty()) return false;
        const auto& last = path.poses.back().pose.position;
        // double dx = last.x - cx, dy = last.y - cy, dz = last.z - cz;
        // return std::sqrt(dx*dx + dy*dy + dz*dz) < goal_tolerance_;

        // 忽略 Z 轴漂移，仅判断 2D 平面到达情况
        double dx = last.x - cx, dy = last.y - cy;
        return std::sqrt(dx*dx + dy*dy) < goal_tolerance_;

    }

    // 4.3 找前视点 : 找到距离机器人当前位置 >= Ld（前视距离）的第一个路径点
    int findLookaheadPoint(const nav_msgs::Path& path,
                           double cx, double cy, double Ld,
                           size_t start_idx) {
        //  从当前跟踪的路径索引 开始 向后遍历                    
        for (size_t i = start_idx; i < path.poses.size(); ++i) {
            double dx = path.poses[i].pose.position.x - cx;
            double dy = path.poses[i].pose.position.y - cy;
            if (std::sqrt(dx*dx + dy*dy) >= Ld) return static_cast<int>(i);
        }
        //  如果遍历到路径终点都没有找到距离大于 Ld 的点， 返回终点索引
        return static_cast<int>(path.poses.size()) - 1;
    }

    // 4.2 动态前视距离     // 核心公式：Ld = L0 + kv·v - kc·|κ| - kd·danger
    double computeDynamicLookahead(double v, double curv, double danger) {
        if (!dyn_lookahead_en_) return lookahead_dist_;
        double Ld = lookahead_dist_
                  + lookahead_kv_ * v
                  - lookahead_kc_ * std::fabs(curv)
                  - lookahead_kd_ * danger;
        return std::max(lookahead_min_, std::min(Ld, lookahead_max_));
    }

    // 4.4 Octomap 斥力
    void computeRepulsiveForce(octomap::OcTree* tree,
                                double cx, double cy, double cz, double current_path_z, double yaw,
                                double& Fx, double& Fy) {
        if (!tree) return;
        double cyaw = std::cos(yaw), syaw = std::sin(yaw);

        double bbx_r = std::max(obs_check_dist_, safe_radius_) + 0.3;      // 包围盒 (BBX)：以机器人为中心，划定一个 3D 立方体区域，只搜索这个区域内的障碍物，节省算力
        //octomap::point3d min_pt(cx - bbx_r, cy - bbx_r, cz + obs_check_h_min_);
        octomap::point3d min_pt(cx - bbx_r, cy - bbx_r, cz - 0.5);                // 向下探测延伸到脚底 
        octomap::point3d max_pt(cx + bbx_r, cy + bbx_r, cz + obs_check_h_max_);   // 向上延伸  obs_check_h_max_ ：检测机器人头部或高处可能碰撞的障碍物

        //  step_thr : 障碍物
        //double step_thr = cz + step_height_tol_;
        double step_thr = current_path_z + step_height_tol_;    // 路径规划的高度 current_path_z     // step_height_tol_ ：允许的台阶高度容差

        ros::Time now = ros::Time::now();

        for (octomap::OcTree::leaf_bbx_iterator
                 it = tree->begin_leafs_bbx(min_pt, max_pt),
                 end = tree->end_leafs_bbx(); it != end; ++it) 
        {
            if (!tree->isNodeOccupied(*it)) continue;      //  跳过空闲节点
            double ox = it.getX(), oy = it.getY(), oz = it.getZ();
            if (oz < step_thr) continue;                   // 跳过低矮节点
            
            // 将 障碍物坐标 从世界坐标系 转到 机器人坐标系（前方为 x 轴）。
            double dxw = ox - cx, dyw = oy - cy;
            double local_x = cyaw * dxw + syaw * dyw;
            if (local_x < -0.1) continue;      //  跳过正后方稍微靠后的障碍物 : 机器人通常是向前走的。 如果后方的障碍物产生斥力，会把机器人向前推。
           
            // 距离与时间衰减过滤
            double dist = std::sqrt(dxw*dxw + dyw*dyw);
            if (dist < 0.05 || dist > safe_radius_) continue;   // 防止距离过近 、 障碍物超出了机器人的安全半径
            double w = 1.0;
            if (decay_en_) {
                w = getDecayWeight(it.getKey(), now);   // 获取时间衰减权重
                if (w < decay_min_weight_) continue;    // 太旧的障碍物直接忽略 ， 幽灵障碍物过滤
            }
            
            // 斥力计算与限幅
            double force = k_rep_ * (1.0 / dist - 1.0 / safe_radius_)
                                  * (1.0 / (dist * dist)) * w;
            // [Bug #16 fix] Per-voxel force clamping (in addition to total clamp)
            force = std::min(force, max_rep_force_);
            Fx += force * (-dxw) / dist;
            Fy += force * (-dyw) / dist;
        }
    }

    // 4.1 computeVirtualWall — 虚拟墙 : 这个函数计算机器人偏离路径的程度，并产生一个将机器人拉回路径中心的“虚拟弹力”
    void computeVirtualWall(const nav_msgs::Path& path, double cx, double cy,
                            size_t cur_idx,
                            double& Fx, double& Fy, double& danger) {
        danger = 0;
        if (path.poses.empty() || cur_idx >= path.poses.size()) {
            return;
        }
        // 计算偏差与死区
        const auto& cp = path.poses[cur_idx].pose.position;
        double dx = cp.x - cx, dy = cp.y - cy;
        double dist = std::sqrt(dx*dx + dy*dy);     // 机器人到当前路径点的距离
        double thr = max_deviation_ * vw_activate_ratio_;
        if (dist <= thr) { return; }                // 机器人距离当前路径点很近（小于 thr），就不产生虚拟墙力
       
        // 危险系数计算 
        danger = std::min(1.0, (dist - thr) / (max_deviation_ - thr + 1e-6));   // 线性映射：将偏离距离 映射为 0~1 的危险系数
        
        // 虚拟弹力计算
        if (dist > 1e-6) {
            double mag = k_wall_ * danger;               // 力的大小与危险系数成正比
            Fx = mag * dx / dist; Fy = mag * dy / dist;  // 指向路径点的单位向量
        }
        if (danger > 0.5) {
            ROS_WARN_THROTTLE(1.0, "Virtual wall: dev=%.3f danger=%.2f", dist, danger);
        }
    }

    // 3.X  紧急停车
    void publishZero() {
        geometry_msgs::Twist cmd;
        cmd_pub_.publish(cmd);
    }

    // 3.X  目标到达后 ： 使用路径最后一点的地面高度  (upright, current height)
    void publishNeutralPosture(double current_z) {
        geometry_msgs::Vector3 posture;
        posture.x = 0.0;    // roll = 0
        posture.y = 0.0;    // pitch = 0 (upright)
        posture.z = current_z;
        posture_pub_.publish(posture);
    }

    // ============================================================
    //  Octomap : OctoMap 的 3D 空间坐标键（ OcTreeKey ）转换为一个 64 位无符号整数
    static uint64_t hashKey(const octomap::OcTreeKey& k) {
        return (static_cast<uint64_t>(k.k[0]) << 32)   //x
             | (static_cast<uint64_t>(k.k[1]) << 16)   //y
             |  static_cast<uint64_t>(k.k[2]);         //z
    }

    //  OcTree ： 更新传感器视野范围内障碍物的“最后观测时间”，并定期清理长时间未观测到的旧障碍物记录
    void updateObservationTimes(octomap::OcTree* tree,
                                 double cx, double cy, double cz) {
        if (!tree) return;
        ros::Time now = ros::Time::now();
        octomap::point3d min_pt(cx - sensor_range_, cy - sensor_range_, cz - sensor_range_);
        octomap::point3d max_pt(cx + sensor_range_, cy + sensor_range_, cz + sensor_range_);

        // Phase 1: collect keys WITHOUT holding observation_mutex_
        std::vector<uint64_t> keys_to_refresh;
        keys_to_refresh.reserve(1024);
        for (octomap::OcTree::leaf_bbx_iterator
                 it = tree->begin_leafs_bbx(min_pt, max_pt),
                 end = tree->end_leafs_bbx(); it != end; ++it) {
            if (tree->isNodeOccupied(*it)) {
                keys_to_refresh.push_back(hashKey(it.getKey()));
            }
        }

        // Phase 2: update map under SHORT lock + run GC
        std::lock_guard<std::mutex> l(observation_mutex_);
        for (uint64_t k : keys_to_refresh) {
            observation_times_[k] = now;
        }

        if (now.toSec() - last_decay_cleanup_t_ > decay_cleanup_period_) {
            last_decay_cleanup_t_ = now.toSec();
            double cutoff = 5.0 * decay_tau_;
            for (auto it = observation_times_.begin();
                 it != observation_times_.end(); ) {
                if ((now - it->second).toSec() > cutoff) {
                    it = observation_times_.erase(it);
                } else {
                    ++it;
                }
            }
        }
    }

    // OcTreeKey : 根据某个障碍物节点最后一次被观测到的时间，计算它当前的  置信度权重
    double getDecayWeight(const octomap::OcTreeKey& key, const ros::Time& now) {
        std::lock_guard<std::mutex> l(observation_mutex_);
        auto it = observation_times_.find(hashKey(key));
        if (it == observation_times_.end()) return 0.3;         // 对于未知的节点，返回一个固定的中间偏低的置信度 0.3
        double dt = std::max(0.0, (now - it->second).toSec());
        return std::exp(-dt / decay_tau_);                      // 指数衰减权重 w = e ^−dt/τ  
    }

    // ============================================================
    //  Gait scheduling (步态调度)
    // ============================================================
    // 步态模式枚举
    //   0 = TROT         (平地快走)
    //   1 = CRAWL         (慢爬, 3 足支撑)
    //   2 = STAIR_CRAWL   (楼梯专用爬行) 
    void publishGaitMode(int mode) {
        std_msgs::Int8 msg;
        msg.data = static_cast<int8_t>(mode);
        gait_pub_.publish(msg);
    }
    
    // 根据 slope 决定步态, 带滞回防抖
    int determineGaitMode(double slope_abs) {
        int new_mode = last_gait_mode_;
        
        switch (last_gait_mode_) {
            case 0: // 当前 TROT
                if (slope_abs > gait_slope_th1_) {
                    new_mode = 1;  // → CRAWL
                }
                break;
                
            case 1: // 当前 CRAWL
                if (slope_abs > gait_slope_th2_) {
                    new_mode = 2;  // → STAIR_CRAWL
                } else if (slope_abs < gait_slope_th1_ - gait_hysteresis_) {
                    new_mode = 0;  // → TROT
                }
                break;
                
            case 2: // 当前 STAIR_CRAWL
                if (slope_abs < gait_slope_th2_ - gait_hysteresis_) {
                    new_mode = 1;  // → CRAWL
                }
                break;
        }
        
        return new_mode;
    }


private:
    // ---- ROS interfaces ----
    ros::NodeHandle pnh_;
    ros::Subscriber odom_sub_, path_sub_, octomap_sub_, metadata_sub_;
    ros::Publisher  cmd_pub_, posture_pub_;
    ros::Timer      timer_;

    ros::Publisher gait_pub_;          // [步态调度] 新增发布者
    std::mutex     gait_mutex_;        // [步态调度] 保护 gait_mode_
    int            last_gait_mode_ = 0; // [步态调度] 上次步态 (防抖)

    // ---- Shared state ----
    std::mutex path_mutex_, octree_mutex_, odom_mutex_, metadata_mutex_;
    std::mutex observation_mutex_;
    std::mutex rng_mutex_;
    std::mutex control_loop_mutex_;  // [Bug #17 fix]

    nav_msgs::Path       path_;
    octomap::OcTree*     octree_;
    geometry_msgs::Pose  current_pose_;
    std::vector<float>   metadata_;

    std::atomic<bool>   path_received_, octomap_received_, odom_received_, goal_reached_;
    std::atomic<size_t> current_path_idx_;
    std::atomic<size_t> path_version_;           // [Bug #20 fix]
    std::atomic<size_t> last_goal_path_version_;  // [Bug #20 fix]
    double last_debug_t_ = 0.0;
    double last_jitter_t_ = 0.0;       // [Bug #22 fix]
    std::mt19937 rng_;

    // ---- Decay state ----
    std::unordered_map<uint64_t, ros::Time> observation_times_;
    double last_decay_cleanup_t_;

    // ---- Parameters: core ----
    double lookahead_dist_, safe_radius_, obs_check_dist_;
    double obs_check_h_min_, obs_check_h_max_, step_height_tol_;
    double k_att_, k_rep_, k_wall_;
    double max_deviation_, vw_activate_ratio_;
    double default_velocity_, min_velocity_, max_angular_vel_;
    double goal_tolerance_, control_rate_;
    bool   use_metadata_vel_, apf_jitter_enabled_;
    double apf_jitter_mag_;
    double max_rep_force_;             // [Bug #16 fix]
    bool   require_octomap_;           // [Bug #19 fix]
    double apf_jitter_min_interval_;   // [Bug #22 fix]

    // ---- Parameters: dynamic lookahead ----
    bool   dyn_lookahead_en_;
    double lookahead_kv_, lookahead_kc_, lookahead_kd_;
    double lookahead_min_, lookahead_max_;

    // ---- Parameters: decay ----
    bool   decay_en_;
    double decay_tau_, sensor_range_;
    double decay_cleanup_period_, decay_min_weight_;


    // ---- Parameters: gait scheduling ----
    bool   gait_schedule_enabled_;
    double gait_slope_th1_;       // trot → crawl
    double gait_slope_th2_;       // crawl → stair
    double gait_hysteresis_;      // 滞回防抖

};
}  // namespace stair_navigation




// main
int main(int argc, char** argv) {
    ros::init(argc, argv, "safe_pure_pursuit_tracker");
    ros::NodeHandle nh;
    ros::NodeHandle pnh("~");

    ros::MultiThreadedSpinner spinner(4);
    stair_navigation::SafePurePursuitTracker tracker(nh, pnh);
    spinner.spin();
    return 0;
}
