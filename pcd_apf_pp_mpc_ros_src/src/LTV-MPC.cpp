#include <ros/ros.h>
#include <nav_msgs/Odometry.h>
#include <nav_msgs/Path.h>
#include <std_msgs/Float32MultiArray.h>
#include <geometry_msgs/Twist.h>
#include <geometry_msgs/PoseStamped.h>
#include <tf2/LinearMath/Quaternion.h>
#include <tf2/LinearMath/Matrix3x3.h>

// ESDF Dependency (Voxblox)
//#include <voxblox_ros/esdf_server.h>
#include <voxblox_msgs/Layer.h>                    // ESDF 消息类型
#include <voxblox/core/esdf_map.h>                 // EsdfMap 类
#include <voxblox/core/layer.h>                     // Layer 类
#include <voxblox/integrator/esdf_integrator.h>    // 反序列化
#include <voxblox_ros/conversions.h>               // 消息转换


// OSQP-Eigen Dependency
#include <Eigen/Dense>
#include <Eigen/Sparse>
#include <OsqpEigen/OsqpEigen.h>

#include <vector>
#include <mutex>
#include <cmath>
#include <limits>
#include <algorithm>

// Gait & Posture
#include <std_msgs/Int8.h>
#include <geometry_msgs/Vector3.h>
#include <atomic>



namespace quadruped_navigation 
{
// ==============================================================================
// 1. 3D-Aware LTV-MPC Solver with OSQP and ESDF
// ==============================================================================

// 状态方程（Pitch-Aware 独轮车模型）:
// x_{k+1}   = x_k + v·cos(pitch)·cos(yaw)·dt
// y_{k+1}   = y_k + v·cos(pitch)·sin(yaw)·dt
// yaw_{k+1} = yaw_k + w·dt

// x = [x,y,θ] ^T     
// u=[v,ω] ^T
// min J = Σ [ w_xy·||x_k - x_ref||²  +  w_yaw·||yaw_k - yaw_ref||² ]   (跟踪)
//       + Σ [ w_u·||u_k||²  +  w_du·||u_k - u_{k-1}||² ]              (控制+平滑)   

// s.t. 动力学约束 (LTV 线性化)
//      ESDF 避障约束 (一阶 Taylor)
//      控制限幅 [-0.15, 0.6] / [-0.8, 0.8]


class MpcOsqpSolver {
public:
    struct Config {
        int N = 15;               
        double dt = 0.1;          
        double w_ref_xy = 50.0;       // XY 跟踪权重 (高优先级)
        double w_ref_yaw = 10.0;      // 航向跟踪权重
        double w_u_v = 1.0;      // 线速度惩罚 (鼓励小速度)  
        double w_u_w = 0.5;      // 角速度惩罚
        
        double w_du_v = 5.0;     // 控制增量 v 惩罚 
        double w_du_w = 2.0;     // 控制增量 w 惩罚         
       
        double safe_dist = 0.35;         // 障碍安全距离 35cm
        double robot_z_offset = 0.3;     // COM 高度 (避免楼梯地面误判)
        
        double v_max = 0.6;
        double v_min = -0.15;    // 最大后退速度 (楼梯安全)
        double w_max = 0.8;

        // Stair handling parameters
        double stair_slope_threshold = 0.35;     // 楼梯坡度阈值 (20°)
        double stair_velocity_cap = 0.15;        // 楼梯段速度上限
        double goal_tolerance = 0.15;            // 到达阈值 15cm
    } cfg;

    MpcOsqpSolver() {
        solver_.settings()->setWarmStart(true);
        solver_.settings()->setVerbosity(false);
    }

    // main  [XY 平面]     /cmd_vel    (v, w) 
    // Eigen::Vector2d solve(const Eigen::Vector3d& current_state,
    //                       const std::vector<std::vector<double>>& ref_traj,
    //                       voxblox::EsdfServer* esdf_server,
    //                       Eigen::Vector2d& last_u) 
    
    // 修改 ： esdf 
    Eigen::Vector2d solve(const Eigen::Vector3d& current_state,
                        const std::vector<std::vector<double>>& ref_traj,
                        voxblox::EsdfMap::Ptr esdf_map,   // ✅ 改为 EsdfMap
                        Eigen::Vector2d& last_u)
    {
        // 角度归一化到 [-π, π]
        auto wrapAngle = [](double angle) {
            while (angle > M_PI)  angle -= 2.0 * M_PI;
            while (angle < -M_PI) angle += 2.0 * M_PI;
            return angle;
        };
        
        double current_yaw = current_state(2);
        double prev_yaw = current_yaw;
        std::vector<double> yaw_cont(ref_traj.size());     // 与参考轨迹长度相同的数组 yaw_cont，用于存储处理后的连续偏航角。
        for (size_t i = 0; i < ref_traj.size(); ++i) {
            double yaw_raw = ref_traj[i][3];
            while (yaw_raw - prev_yaw > M_PI)  yaw_raw -= 2.0 * M_PI;
            while (yaw_raw - prev_yaw < -M_PI) yaw_raw += 2.0 * M_PI;
           
            yaw_cont[i] = yaw_raw;   // 将处理后的连续偏航角 存入结果数组中
            prev_yaw = yaw_raw;
        }                            
        
        int nx = 3; // State: [x, y, yaw]
        int nu = 2; // Control: [v, w]
        int N = cfg.N;
        
        int num_vars = (N + 1) * nx + N * nu;
        int num_cons = nx + N * nx + N + N * nu; 

        Eigen::SparseMatrix<double> P(num_vars, num_vars);
        Eigen::VectorXd q = Eigen::VectorXd::Zero(num_vars);
        Eigen::SparseMatrix<double> A(num_cons, num_vars);
        Eigen::VectorXd l = Eigen::VectorXd::Zero(num_cons);
        Eigen::VectorXd u = Eigen::VectorXd::Zero(num_cons);

        std::vector<Eigen::Triplet<double>> P_triplets;
        std::vector<Eigen::Triplet<double>> A_triplets;

        // 2.3.1 控制增量惩罚  Control Increment Penalty 
        // J_du =  Σ ||u_k - u_{k-1}||²_Q_du  =  Σ (u_k - u_{k-1})^T Q_du (u_k - u_{k-1})
        int u0_idx = (N + 1) * nx;
        //  Δu_0 = u_0 - last_u  (与上一时刻实际控制比较)
        P_triplets.emplace_back(u0_idx, u0_idx, cfg.w_du_v);
        q(u0_idx) += -cfg.w_du_v * last_u(0);
        P_triplets.emplace_back(u0_idx + 1, u0_idx + 1, cfg.w_du_w);
        q(u0_idx + 1) += -cfg.w_du_w * last_u(1);

        // Δu_k = u_k - u_{k-1} (k >= 1)
        for (int i = 1; i < N; ++i) {
            int u_k      = (N + 1) * nx + i * nu;
            int u_k_prev = (N + 1) * nx + (i - 1) * nu;
            
            // 对称填入 4 个位置:  (k,k), (k-1,k-1), (k,k-1), (k-1,k)
            P_triplets.emplace_back(u_k,           u_k,           cfg.w_du_v);
            P_triplets.emplace_back(u_k_prev,      u_k_prev,      cfg.w_du_v);
            P_triplets.emplace_back(u_k,           u_k_prev,     -cfg.w_du_v);
            P_triplets.emplace_back(u_k_prev,      u_k,          -cfg.w_du_v);
            
            P_triplets.emplace_back(u_k + 1,       u_k + 1,       cfg.w_du_w);
            P_triplets.emplace_back(u_k_prev + 1,  u_k_prev + 1,  cfg.w_du_w);
            P_triplets.emplace_back(u_k + 1,       u_k_prev + 1, -cfg.w_du_w);
            P_triplets.emplace_back(u_k_prev + 1,  u_k + 1,      -cfg.w_du_w);
        }

        // 2.3.2 状态跟踪代价
        // Cost Function P, q
        // J_track = Σ ½ w (x - x_ref)²  =  Σ [ ½ w x² - w x_ref · x + const ]
        for (int i = 0; i <= N; ++i) {
            int idx = std::min(i, (int)ref_traj.size() - 1);
            double ref_x = ref_traj[idx][0];
            double ref_y = ref_traj[idx][1];
            double ref_yaw = yaw_cont[idx];

            int x_idx = i * nx;
            P_triplets.emplace_back(x_idx, x_idx, cfg.w_ref_xy);           // x 跟踪
            P_triplets.emplace_back(x_idx + 1, x_idx + 1, cfg.w_ref_xy);   // y 跟踪
            P_triplets.emplace_back(x_idx + 2, x_idx + 2, cfg.w_ref_yaw);  // yaw 跟踪

            q(x_idx) = -cfg.w_ref_xy * ref_x;      // 线性项
            q(x_idx + 1) = -cfg.w_ref_xy * ref_y;
            q(x_idx + 2) = -cfg.w_ref_yaw * ref_yaw;
        }

        // 2.3.3 控制能量代价
        for (int i = 0; i < N; ++i) {
            int u_idx = (N + 1) * nx + i * nu;
            P_triplets.emplace_back(u_idx, u_idx, cfg.w_u_v);          // ||v||²
            P_triplets.emplace_back(u_idx + 1, u_idx + 1, cfg.w_u_w);  // ||w||²
        }

        int cons_idx = 0;

        // 2.4 约束构建
        // 2.4.1 初始状态约束
        for (int r = 0; r < nx; ++r) {
            A_triplets.emplace_back(cons_idx + r, r, 1.0);
            l(cons_idx + r) = current_state(r);
            u(cons_idx + r) = current_state(r);   // 上下界相等 = 硬约束
        }
        cons_idx += nx;

        // 2.4.2 LTV 动力学约束
        // yaw_{k+1} - yaw_k - w·dt = 0
        for (int i = 0; i < N; ++i) {
            int idx = std::min(i, (int)ref_traj.size() - 1);
            int next_idx = std::min(i + 1, (int)ref_traj.size() - 1);
            
            double yaw_ref = yaw_cont[idx];
            double pitch_ref = ref_traj[idx][4];
            double v_ref = ref_traj[idx][5];
            double dt = cfg.dt;

            double cos_p = std::cos(pitch_ref);
            // 3D 扩展 Pitch-Aware 模型:   x' = v·cos(pitch) · cos(yaw) = v_xy · cos(yaw) 
            double v_xy = v_ref * cos_p;    // 速度在 XY 平面的投影

            int x_k = i * nx;
            int x_k1 = (i + 1) * nx;
            int u_k = (N + 1) * nx + i * nu;

            A_triplets.emplace_back(cons_idx, x_k1, 1.0);        // x_{k+1}
            A_triplets.emplace_back(cons_idx, x_k, -1.0);        // -x_k
            A_triplets.emplace_back(cons_idx, x_k + 2, v_xy * std::sin(yaw_ref) * dt);    // yaw 系数
            A_triplets.emplace_back(cons_idx, u_k, -std::cos(yaw_ref) * cos_p * dt);      // v 系数
            //  l(cons_idx) 常数项
            l(cons_idx) = ref_traj[next_idx][0] - ref_traj[idx][0] + v_xy * std::sin(yaw_ref) * dt * yaw_ref - std::cos(yaw_ref) * cos_p * dt * v_ref;
            u(cons_idx) = l(cons_idx);
            
            A_triplets.emplace_back(cons_idx + 1, x_k1 + 1, 1.0);
            A_triplets.emplace_back(cons_idx + 1, x_k + 1, -1.0);
            A_triplets.emplace_back(cons_idx + 1, x_k + 2, -v_xy * std::cos(yaw_ref) * dt);
            A_triplets.emplace_back(cons_idx + 1, u_k, -std::sin(yaw_ref) * cos_p * dt);
            l(cons_idx + 1) = ref_traj[next_idx][1] - ref_traj[idx][1] - v_xy * std::cos(yaw_ref) * dt * yaw_ref - std::sin(yaw_ref) * cos_p * dt * v_ref;
            u(cons_idx + 1) = l(cons_idx + 1);

            A_triplets.emplace_back(cons_idx + 2, x_k1 + 2, 1.0);
            A_triplets.emplace_back(cons_idx + 2, x_k + 2, -1.0);
            A_triplets.emplace_back(cons_idx + 2, u_k + 1, -dt);
            // l(cons_idx + 2) = yaw_cont[next_idx] - yaw_cont[idx];
            // u(cons_idx + 2) = l(cons_idx + 2);

            // 修改 1: 修正 偏航角 动力学常数项
            l(cons_idx + 2) = 0.0; // 此处必须为 0，不能是参考航向差
            u(cons_idx + 2) = 0.0;

            cons_idx += nx;
        }

        // 2.4.3 ESDF 避障约束
        // 在参考轨迹点 p_ref 处一阶泰勒线性化 :
        // d(p_k) ≈ d(p_ref) + ∇d(p_ref)^T * (p_k − p_ref)
        // 其中： d(p_ref) 是参考点处的 ESDF 距离值（代码中为 dist）;
        //       ∇d(p_ref) 是参考点处的距离梯度（代码中为 obs_grad）。 梯度物理意义是：指向远离障碍物方向的单位向量。 
        for (int i = 1; i <= N; ++i) {
            double dist = 10.0;
            Eigen::Vector3d obs_grad = Eigen::Vector3d::Zero();
            
            int idx = std::min(i, (int)ref_traj.size() - 1);
            Eigen::Vector3d query_pos(ref_traj[idx][0], ref_traj[idx][1], ref_traj[idx][2] + cfg.robot_z_offset);

            // if (esdf_server && esdf_server->getEsdfMapPtr()) {
            //     esdf_server->getEsdfMapPtr()->getDistanceAndGradientAtPosition(query_pos, &dist, &obs_grad);
            // }

            // 查询 ESDF（欧几里得符号距离场）获取 障碍物距离 和 梯度
            if (esdf_map) {
                esdf_map->getDistanceAndGradientAtPosition(
                    query_pos, &dist, &obs_grad);
            }

            int x_k = i * nx;
            Eigen::Vector2d grad_xy(obs_grad(0), obs_grad(1));
            
            // d(p_k) ≥ d_safe   ----  d(p_k) - d_safe ≥ 0   // Ax ≥ b
            if (dist < cfg.safe_dist + 0.2 && grad_xy.norm() > 1e-3) {
                grad_xy.normalize();
                A_triplets.emplace_back(cons_idx, x_k, grad_xy(0));      // 梯度方向约束
                A_triplets.emplace_back(cons_idx, x_k + 1, grad_xy(1));
                // 一阶 Taylor
                l(cons_idx) = cfg.safe_dist - dist + grad_xy(0) * query_pos(0) + grad_xy(1) * query_pos(1);
            } else {
                // Keep sparsity pattern consistent with zero padding
                //A_triplets.emplace_back(cons_idx, x_k,     0.0);
                //A_triplets.emplace_back(cons_idx, x_k + 1, 0.0);
                
                // 不激活: 用 1e-6 占位保持稀疏模式
                // 使用 1e-6 替代 0.0，强行保留矩阵的非零结构
                A_triplets.emplace_back(cons_idx, x_k,     1e-6);
                A_triplets.emplace_back(cons_idx, x_k + 1, 1e-6);
                l(cons_idx) = -OsqpEigen::INFTY;        // 单边约束 (>=)
            }
            u(cons_idx) = OsqpEigen::INFTY;   // 单边约束 (>=)
            cons_idx += 1;
        }

        // 2.4.4 控制限幅约束
        for (int i = 0; i < N; ++i) {
            int u_k = (N + 1) * nx + i * nu;
            A_triplets.emplace_back(cons_idx, u_k, 1.0);
            
            l(cons_idx) = cfg.v_min;     // -0.15 (楼梯段防后退失控)
            u(cons_idx) = cfg.v_max;

            A_triplets.emplace_back(cons_idx + 1, u_k + 1, 1.0);
            l(cons_idx + 1) = -cfg.w_max;    // -0.8
            u(cons_idx + 1) = cfg.w_max;
            
            cons_idx += nu;
        }

        P.setFromTriplets(P_triplets.begin(), P_triplets.end());
        A.setFromTriplets(A_triplets.begin(), A_triplets.end());

        // 绝对不能调用 clear 系列函数，直接 update 即可
        //solver_.data()->clearHessianMatrix();
        //solver_.data()->clearLinearConstraintsMatrix();
        
        // 2.5 OSQP 求解
        // 首次: 完整初始化
        if (!is_solver_initialized_) {
            solver_.data()->setNumberOfVariables(num_vars);
            solver_.data()->setNumberOfConstraints(num_cons);
            solver_.data()->setHessianMatrix(P);
            solver_.data()->setGradient(q);
            solver_.data()->setLinearConstraintsMatrix(A);
            solver_.data()->setLowerBound(l);
            solver_.data()->setUpperBound(u);

            // ... 设置所有矩阵 ...
            solver_.initSolver();
            is_solver_initialized_ = true;
        } else {
            solver_.updateHessianMatrix(P);
            solver_.updateGradient(q);
            solver_.updateLinearConstraintsMatrix(A);
            solver_.updateBounds(l, u);
        }

        // 求解
        if (solver_.solveProblem() == OsqpEigen::ErrorExitFlag::NoError) {
            Eigen::VectorXd qp_sol = solver_.getSolution();
            int u0_idx = (N + 1) * nx;
            last_u = Eigen::Vector2d(qp_sol(u0_idx), qp_sol(u0_idx + 1));
            last_solve_ok_ = true;
        } else {
            // 求解失败 → 安全停车
            ROS_ERROR_THROTTLE(1.0, "MPC OSQP solver failed! Publishing zero velocity.");
            last_u = Eigen::Vector2d::Zero();
            last_solve_ok_ = false;
        }

        return last_u;
    }

// -------------------------------   ----------------- ---------------------------
private:
    OsqpEigen::Solver solver_;
    bool is_solver_initialized_ = false;
    bool last_solve_ok_ = true; 
};



// ==============================================================================
// 2. ROS MPC Tracking Node
// ==============================================================================
class MpcQuadrupedNode {
public:
    // MpcQuadrupedNode(ros::NodeHandle& nh, ros::NodeHandle& pnh)
    //     : nh_(nh), pnh_(pnh), esdf_server_(nh, pnh)
    MpcQuadrupedNode(ros::NodeHandle& nh, ros::NodeHandle& pnh)
        : nh_(nh), pnh_(pnh) 
    {
        
        odom_sub_ = nh_.subscribe("/Odometry", 10, &MpcQuadrupedNode::odomCallback, this);
        path_sub_ = nh_.subscribe("/planned_3d_path", 1, &MpcQuadrupedNode::pathCallback, this);
        meta_sub_ = nh_.subscribe("/path_metadata", 1, &MpcQuadrupedNode::metaCallback, this);

        // [新增] 订阅外部 voxblox 节点发布的 ESDF
        esdf_sub_ = nh_.subscribe(
            "/voxblox_esdf_map",        // 与 launch 文件中的 remap 一致
            1,                          // 缓冲 1 帧（ESDF 消息很大）
            &MpcQuadrupedNode::esdfCallback,this);

        cmd_pub_ = nh_.advertise<geometry_msgs::Twist>("/cmd_vel", 10);
        posture_pub_ = nh_.advertise<geometry_msgs::Vector3>("/dog_posture_cmd", 10);
        gait_pub_    = nh_.advertise<std_msgs::Int8>("/dog_gait_mode", 10);
        
        pnh_.param("control_rate", control_rate_, 20.0);
        pnh_.param("gait_schedule_enabled", gait_schedule_enabled_, true);
        pnh_.param("gait_slope_th1", gait_slope_th1_, 0.15);    // trot→crawl
        pnh_.param("gait_slope_th2", gait_slope_th2_, 0.35);    // crawl→stair
        pnh_.param("gait_hysteresis", gait_hysteresis_, 0.05);

        timer_ = nh_.createTimer(ros::Duration(1.0 / control_rate_), &MpcQuadrupedNode::controlLoop, this);
        last_u_ = Eigen::Vector2d::Zero();
    }

private:
    void odomCallback(const nav_msgs::Odometry::ConstPtr& msg) {
        std::lock_guard<std::mutex> lock(odom_mutex_);
        current_pose_ = msg->pose.pose;
        odom_ready_ = true;
    }

    //  存储格式: [x, y, z, yaw, pitch]
    void pathCallback(const nav_msgs::Path::ConstPtr& msg) {
        std::lock_guard<std::mutex> lock(path_mutex_);
        dense_path_.clear();
        for (const auto& p : msg->poses) {
            tf2::Quaternion q(p.pose.orientation.x, p.pose.orientation.y, p.pose.orientation.z, p.pose.orientation.w);
            tf2::Matrix3x3 m(q);
            double roll, pitch, yaw;
            m.getRPY(roll, pitch, yaw);
            dense_path_.push_back({p.pose.position.x, p.pose.position.y, p.pose.position.z, yaw, pitch});
        }
        path_version_.fetch_add(1);
        checkReady();
    }

    //  存储格式:  [curvature, pitch, slope, velocity]   2D曲率 俯仰角 坡度 速度
    void metaCallback(const std_msgs::Float32MultiArray::ConstPtr& msg) {
        std::lock_guard<std::mutex> lock(path_mutex_);
        if (msg->layout.dim.size() < 2) {
            ROS_ERROR_THROTTLE(2.0, "Invalid metadata layout: dim.size() < 2");
            return;
        }
        if (msg->layout.dim[1].size < 4) {
            ROS_ERROR_THROTTLE(2.0, "Invalid metadata: fields per point < 4");
            return;
        }
        
        velocities_.clear();
        int n_points = msg->layout.dim[0].size;
        int stride   = msg->layout.dim[1].stride;   
        
        for (int i = 0; i < n_points; ++i) {
            size_t idx = i * stride + 3;
            if (idx >= msg->data.size()) {    // 越界保护
                ROS_WARN("Metadata index out of range at i=%d", i);
                break;
            }
            velocities_.push_back(msg->data[idx]);
        }
        meta_version_.fetch_add(1);
        checkReady();
    }

    // 确保 path 和 metadata 版本一致后才生效
    void checkReady() {
        size_t pv = path_version_.load();
        size_t mv = meta_version_.load();
        if (!dense_path_.empty() && 
            dense_path_.size() == velocities_.size() &&
            pv == mv && pv != last_ready_version_) {
            path_ready_ = true;
            last_ready_version_ = pv;
            ROS_INFO("Path ready: %zu points (v%zu)", dense_path_.size(), pv);
        }
    }

    // 新增 ： 接收外部 voxblox 节点发布的 ESDF Layer 消息
    void esdfCallback(const voxblox_msgs::Layer::ConstPtr& msg) {
        // 1. 反序列化消息为 voxblox::Layer<EsdfVoxel>
        voxblox::Layer<voxblox::EsdfVoxel>::Ptr layer(
            new voxblox::Layer<voxblox::EsdfVoxel>());
        
        if (!voxblox::deserializeMsgToLayer(
                *msg, layer.get())) {
            ROS_ERROR_THROTTLE(5.0, "Failed to deserialize ESDF layer");
            return;
        }
        
        // 2. 包装为 EsdfMap (供查询使用)
        {
            std::lock_guard<std::mutex> lock(esdf_mutex_);
            esdf_map_ptr_.reset(new voxblox::EsdfMap(layer));
        }
        
        if (!esdf_ready_) {
            esdf_ready_ = true;
            ROS_INFO("ESDF map received: %zu blocks",
                     layer->getNumberOfAllocatedBlocks());
        }
    }

    // -------------------------------   ----------------- ---------------------------
    // 6.1 提取参考轨迹 (参考轨迹分段线性插值)   
    // ref[i] = [x, y, z, yaw, pitch, v_ref]
    std::vector<std::vector<double>> extractReferenceHorizon(
        const Eigen::Vector3d& current_pos,                     // 机器人当前位置 [x, y, z]
        const std::vector<std::vector<double>>& path_snapshot,  // 全局路径快照   [x, y, z, yaw, pitch]
        const std::vector<double>& vel_snapshot)                // 每点速度建议
    {
        // 3.1 初始化与边界检查
        int N = mpc_solver_.cfg.N;     // 15 (预测步数)
        double dt = mpc_solver_.cfg.dt;
        std::vector<std::vector<double>> ref(N + 1, std::vector<double>(6, 0.0));
        if (path_snapshot.empty() || vel_snapshot.empty() ||
            path_snapshot.size() != vel_snapshot.size()) {
            return ref;
        }

        // 3.2 搜索最近路径点 , ： O(n) 遍历路径，找到离机器人当前位置最近的路径点索引
        int closest_idx = 0;
        double min_dist = std::numeric_limits<double>::max();
        for (size_t i = 0; i < path_snapshot.size(); ++i) {
            double dist = std::hypot(path_snapshot[i][0] - current_pos.x(), 
                                    path_snapshot[i][1] - current_pos.y());
            if (dist < min_dist) {
                min_dist = dist;
                closest_idx = i;
            }
        }

        // 3.3 时间采样循环
        int idx = closest_idx;
        double cumulative_time = 0.0;

        for (int i = 0; i <= N; ++i)  // 生成 N+1=16 个参考点
        {
            double target_time = i * dt;     // 目标时间: 0, 0.1, 0.2, ..., 1.5s
            while (idx < (int)path_snapshot.size() - 1) 
            {
                // 3.3.1 根据当前段的 弧长和速度 建议，计算通过该段所需的时间。
                double v_curr = std::max(vel_snapshot[idx], 0.05);     // 当前段速度 (下限 0.05)
                double seg_dist = std::hypot(path_snapshot[idx+1][0] - path_snapshot[idx][0], 
                                            path_snapshot[idx+1][1] - path_snapshot[idx][1]);
                double seg_time = seg_dist / v_curr;                    // 该段耗时
                
                // 3.3.2 判断目标点是否在当前段内 :  如果目标时间落在当前段内，则进行线性插值采样
                if (cumulative_time + seg_time >= target_time) {
                    // ratio = (target_time - cumulative_time) / seg_time
                    double ratio = (target_time - cumulative_time) / std::max(seg_time, 1e-5);
                    
                    // P_target = P_start + ratio × (P_end - P_start)
                    ref[i][0] = path_snapshot[idx][0] + ratio * (path_snapshot[idx+1][0] - path_snapshot[idx][0]);
                    ref[i][1] = path_snapshot[idx][1] + ratio * (path_snapshot[idx+1][1] - path_snapshot[idx][1]);
                    ref[i][2] = path_snapshot[idx][2] + ratio * (path_snapshot[idx+1][2] - path_snapshot[idx][2]);
                    
                    double yaw_diff = path_snapshot[idx+1][3] - path_snapshot[idx][3];
                    while (yaw_diff > M_PI)  yaw_diff -= 2.0 * M_PI;
                    while (yaw_diff < -M_PI) yaw_diff += 2.0 * M_PI;
                    ref[i][3] = path_snapshot[idx][3] + ratio * yaw_diff;
                    
                    ref[i][4] = path_snapshot[idx][4] + ratio * (path_snapshot[idx+1][4] - path_snapshot[idx][4]);
                    ref[i][5] = v_curr;
                    break;
                }
                cumulative_time += seg_time;
                idx++;
            }
            
            // 3.4 兜底处理 : 当 target_time 超出路径总时长（机器人快到终点）时， 用最后一个路径点填充剩余参考点
            if (idx >= (int)path_snapshot.size() - 1) {
                ref[i] = {path_snapshot.back()[0], path_snapshot.back()[1], path_snapshot.back()[2], 
                        path_snapshot.back()[3], path_snapshot.back()[4], 
                        std::max(vel_snapshot.back(), 0.05)};
            }
        }
        return ref;
    }

    // main
    void controlLoop(const ros::TimerEvent&) {
       
         // 1. 就绪检查 (未就绪发零速度)
        //if (!odom_ready_ || !path_ready_) 
        if (!odom_ready_ || !path_ready_ || !esdf_ready_) 
        {
            ROS_WARN_THROTTLE(2.0, 
                "Waiting for odom/path/esdf (%d/%d/%d)...",
                (int)odom_ready_.load(), (int)path_ready_.load(), 
                (int)esdf_ready_.load());

            geometry_msgs::Twist zero_cmd;
            cmd_pub_.publish(zero_cmd);
            return;
        }
        
        // 2. 快照  位姿
        geometry_msgs::Pose pose;
        { 
            std::lock_guard<std::mutex> lock(odom_mutex_); 
            pose = current_pose_; 
        }

        // 3. 检查位姿有效性 (奇异四元数或NaN)
        tf2::Quaternion q(pose.orientation.x, pose.orientation.y, 
                          pose.orientation.z, pose.orientation.w);
        double qnorm = std::sqrt(q.x()*q.x() + q.y()*q.y() + 
                                 q.z()*q.z() + q.w()*q.w());
        if (std::abs(qnorm - 1.0) > 0.05 || qnorm < 1e-6) {
            ROS_WARN_THROTTLE(2.0, "Invalid quaternion (norm=%.3f)", qnorm);
            geometry_msgs::Twist zero_cmd;
            cmd_pub_.publish(zero_cmd);
            return;
        }
        q.normalize();
        tf2::Matrix3x3 m(q);
        double roll, pitch, yaw;
        m.getRPY(roll, pitch, yaw);
        if (!std::isfinite(yaw)) {
            ROS_WARN_THROTTLE(2.0, "NaN in yaw, skipping");
            geometry_msgs::Twist zero_cmd;
            cmd_pub_.publish(zero_cmd);
            return;
        }
        Eigen::Vector3d current_state(pose.position.x, pose.position.y, yaw);

        // 4. 快照  路径 (锁内仅拷贝)
        std::vector<std::vector<double>> path_snapshot;
        std::vector<double> vel_snapshot;
        {
            std::lock_guard<std::mutex> lock(path_mutex_);
            path_snapshot = dense_path_;
            vel_snapshot  = velocities_;
        }
        if (path_snapshot.empty() || vel_snapshot.empty() ||
            path_snapshot.size() != vel_snapshot.size()) {
            geometry_msgs::Twist zero_cmd;
            cmd_pub_.publish(zero_cmd);
            return;
        }

        // 5. 检查是否到达目标点 
        double dx_goal = path_snapshot.back()[0] - current_state.x();
        double dy_goal = path_snapshot.back()[1] - current_state.y();
        double dist_goal = std::sqrt(dx_goal*dx_goal + dy_goal*dy_goal);
        
        if (dist_goal < mpc_solver_.cfg.goal_tolerance) {
            if (!goal_reached_) {
                ROS_INFO("Goal reached! Stopping.");
                goal_reached_ = true;
            }
            geometry_msgs::Twist zero_cmd;
            cmd_pub_.publish(zero_cmd);
            geometry_msgs::Vector3 posture;
            posture.x = 0.0;  posture.y = 0.0;  posture.z = pose.position.z;
            posture_pub_.publish(posture);
            return;
        }
        goal_reached_ = false;

        // 6. 提取参考轨迹 (参考轨迹分段线性插值)
        std::vector<std::vector<double>> ref_horizon = 
            extractReferenceHorizon(current_state, path_snapshot, vel_snapshot);

        // 新增 ： 安全提取 ESDF Map 智能指针，再传入 MPC 求解
        std::shared_ptr<voxblox::EsdfMap> current_esdf_map;
        {
            std::lock_guard<std::mutex> lock(esdf_mutex_);
            current_esdf_map = esdf_map_ptr_;
        }

        // Eigen::Vector2d opt_u = mpc_solver_.solve(current_state, ref_horizon, 
        //                                            &esdf_server_, last_u_);

        // 7. MPC 求解
        Eigen::Vector2d opt_u = mpc_solver_.solve(current_state, ref_horizon, 
                                                        current_esdf_map, last_u_);

        // 8. 楼梯段强制减速
        double current_pitch_ref = ref_horizon[0][4];
        double slope_abs = std::abs(current_pitch_ref);
        if (slope_abs > mpc_solver_.cfg.stair_slope_threshold) {
            // opt_u(0) = std::max(-mpc_solver_.cfg.v_min, 
            //                     std::min(opt_u(0), mpc_solver_.cfg.stair_velocity_cap));

            // 正确限制速度在 [-stair_velocity_cap, stair_velocity_cap] 之间
            opt_u(0) = std::max(-mpc_solver_.cfg.stair_velocity_cap, 
                                std::min(opt_u(0), mpc_solver_.cfg.stair_velocity_cap));
        }

        // 9. 发布速度指令
        geometry_msgs::Twist cmd;
        cmd.linear.x  = opt_u(0);
        cmd.angular.z = opt_u(1);
        cmd_pub_.publish(cmd);

        // 10. 发布姿态指令  -- 楼梯场景
        //路径点 Z = 3.45m (楼梯第 15 级)
        //         ↓
        // MPC 不处理 Z, 但 ref_horizon 提取了 Z
        //         ↓
        // posture.z = 3.45m 发布给下游
        geometry_msgs::Vector3 posture;
        double ref_pitch = ref_horizon[0][4];
        double ref_z     = ref_horizon[0][2];
        
        // 路径点 Pitch = 0.30 rad (17°, 楼梯坡度)
        //         ↓
        // MPC 动力学约束中使用 pitch_ref (见 2.3)
        //         ↓
        // posture.y = 0.30 发布给下游
        posture.x = estimateRollFromEsdf(current_state, yaw);
        posture.y = ref_pitch;           
        posture.z = ref_z;              
        posture_pub_.publish(posture);

        // 11. 步态调度
        if (gait_schedule_enabled_) {
            int new_gait = determineGaitMode(slope_abs);
            if (new_gait != last_gait_mode_) {
                ROS_INFO("Gait switch: %d -> %d (slope=%.1f deg)", 
                         last_gait_mode_, new_gait, slope_abs * 180.0 / M_PI);
                last_gait_mode_ = new_gait;
            }
            std_msgs::Int8 gait_msg;
            gait_msg.data = static_cast<int8_t>(last_gait_mode_);
            gait_pub_.publish(gait_msg);
        }
    }
      
    
    /* 
    double estimateRollFromEsdf(const Eigen::Vector3d& current_pos, double yaw) {
        double sample_offset = 0.15;  
        double cos_y = std::cos(yaw), sin_y = std::sin(yaw);
        
        double left_x  = current_pos.x() - sin_y * sample_offset;
        double left_y  = current_pos.y() + cos_y * sample_offset;
        double right_x = current_pos.x() + sin_y * sample_offset;
        double right_y = current_pos.y() - cos_y * sample_offset;
        
        double z_left = current_pos.z(), z_right = current_pos.z();
        
        if (esdf_server_.getEsdfMapPtr()) {
            double dist_l, dist_r;
            Eigen::Vector3d grad_l, grad_r;
            
            Eigen::Vector3d left_pos(left_x, left_y, current_pos.z() - 0.2);
            Eigen::Vector3d right_pos(right_x, right_y, current_pos.z() - 0.2);
            
            if (esdf_server_.getEsdfMapPtr()->getDistanceAndGradientAtPosition(
                    left_pos, &dist_l, &grad_l)) {
                z_left = current_pos.z() - 0.2 + dist_l;
            }
            if (esdf_server_.getEsdfMapPtr()->getDistanceAndGradientAtPosition(
                    right_pos, &dist_r, &grad_r)) {
                z_right = current_pos.z() - 0.2 + dist_r;
            }
        }
        
        double roll = std::atan2(z_left - z_right, 2.0 * sample_offset);
        return std::max(-0.35, std::min(0.35, roll));
    }
    */
    
    
    // 10.1 楼梯场景 Roll 估计 (机体横滚目标, 来自 ESDF 估计)  :
    // ESDF 查询: 机器人左侧地面 z=3.45m, 右侧 z=3.40m
    //     ↓
    // roll = atan2(0.05, 0.30) = 0.17 rad (9.5°)
    //     ↓
    //posture.x = 0.17 发布给下游
    // esdf 
    double estimateRollFromEsdf(const Eigen::Vector3d& current_pos, double yaw) {
        double sample_offset = 0.15;
        double cos_y = std::cos(yaw), sin_y = std::sin(yaw);
        
        double left_x  = current_pos.x() - sin_y * sample_offset;
        double left_y  = current_pos.y() + cos_y * sample_offset;
        double right_x = current_pos.x() + sin_y * sample_offset;
        double right_y = current_pos.y() - cos_y * sample_offset;
        
        double z_left = current_pos.z(), z_right = current_pos.z();
        
        // [修改] 使用 esdf_map_ptr_ 替代 esdf_server_
        std::shared_ptr<voxblox::EsdfMap> esdf_snapshot;
        {
            std::lock_guard<std::mutex> lock(esdf_mutex_);
            esdf_snapshot = esdf_map_ptr_;
        }
        
        if (esdf_snapshot) {
            double dist_l, dist_r;
            Eigen::Vector3d grad_l, grad_r;
            
            Eigen::Vector3d left_pos(left_x, left_y, current_pos.z() - 0.2);
            Eigen::Vector3d right_pos(right_x, right_y, current_pos.z() - 0.2);
            
            if (esdf_snapshot->getDistanceAndGradientAtPosition(
                    left_pos, &dist_l, &grad_l)) {
                z_left = current_pos.z() - 0.2 + dist_l;
            }
            if (esdf_snapshot->getDistanceAndGradientAtPosition(
                    right_pos, &dist_r, &grad_r)) {
                z_right = current_pos.z() - 0.2 + dist_r;
            }
        }
        
        double roll = std::atan2(z_left - z_right, 2.0 * sample_offset);
        return std::max(-0.35, std::min(0.35, roll));
    }
        
    
    // 11.1 步态调度 :     
    // 滞回机制：避免坡度在阈值附近抖动时频繁切换步态。
    //     坡度 ↑
    // 20° ─────────── STAIR (2)
    //     ↑ ↓ 滞回 3°
    // 8.5° ────────── CRAWL (1)
    //     ↑ ↓ 滞回 3°
    // 0° ─────────── TROT (0)
    int determineGaitMode(double slope_abs) {
        int new_mode = last_gait_mode_;
        switch (last_gait_mode_) {
            case 0:  
                if (slope_abs > gait_slope_th1_) new_mode = 1;
                break;
            case 1:  
                if (slope_abs > gait_slope_th2_) new_mode = 2;
                else if (slope_abs < gait_slope_th1_ - gait_hysteresis_) new_mode = 0;   //  gait_hysteresis_ : 0.05 rad
                break;
            case 2:      // 陡坡模式
                if (slope_abs < gait_slope_th2_ - gait_hysteresis_) new_mode = 1;
                break;
        }
        return new_mode;
    }

    // -------------------------------   ----------------- ---------------------------

    ros::NodeHandle nh_, pnh_;
    ros::Subscriber odom_sub_, path_sub_, meta_sub_;
    ros::Publisher cmd_pub_, posture_pub_, gait_pub_;
    ros::Timer timer_;

    //voxblox::EsdfServer esdf_server_;
    // ESDF 订阅相关
    ros::Subscriber esdf_sub_;
    std::shared_ptr<voxblox::EsdfMap> esdf_map_ptr_;   // 反序列化后的 ESDF 地图
    std::mutex esdf_mutex_;                             // 保护 esdf_map_ptr_
    std::atomic<bool> esdf_ready_{false};                // ESDF 是否就绪
    
    MpcOsqpSolver mpc_solver_;
    
    std::mutex odom_mutex_, path_mutex_;
    geometry_msgs::Pose current_pose_;
    std::vector<std::vector<double>> dense_path_;
    std::vector<double> velocities_;
    
    double control_rate_;
    Eigen::Vector2d last_u_;

    std::atomic<bool> odom_ready_{false};
    std::atomic<bool> path_ready_{false};
    std::atomic<bool> goal_reached_{false};     
    std::atomic<size_t> path_version_{0};       
    std::atomic<size_t> meta_version_{0};       
    std::atomic<size_t> last_ready_version_{0}; 
    
    int last_gait_mode_ = 0;     

    bool gait_schedule_enabled_;
    double gait_slope_th1_;
    double gait_slope_th2_;
    double gait_hysteresis_;

};

} // namespace quadruped_navigation





int main(int argc, char** argv) {
    ros::init(argc, argv, "mpc_esdf_tracker");
    ros::NodeHandle nh;
    ros::NodeHandle pnh("~");

    quadruped_navigation::MpcQuadrupedNode node(nh, pnh);
    
    ros::AsyncSpinner spinner(4);
    spinner.start();
    ros::waitForShutdown();
    
    return 0;
}