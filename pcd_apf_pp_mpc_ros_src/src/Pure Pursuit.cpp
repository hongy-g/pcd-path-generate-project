#include <ros/ros.h>
#include <nav_msgs/Path.h>
#include <nav_msgs/Odometry.h>
#include <geometry_msgs/Twist.h>
#include <geometry_msgs/Vector3.h> // 用于发送 Pitch 和 Z
#include <tf2/LinearMath/Quaternion.h>
#include <tf2/LinearMath/Matrix3x3.h>
#include <cmath>

class PurePursuit3D {
public:
    PurePursuit3D(ros::NodeHandle& nh) {
        odom_sub_ = nh.subscribe("/Odometry", 10, &PurePursuit3D::odomCallback, this);
        path_sub_ = nh.subscribe("/planned_3d_path", 1, &PurePursuit3D::pathCallback, this);
        cmd_pub_ = nh.advertise<geometry_msgs::Twist>("/cmd_vel", 10);
        posture_pub_ = nh.advertise<geometry_msgs::Vector3>("/dog_posture_cmd", 10); // 自定义姿态话题
    }

private:
    void pathCallback(const nav_msgs::Path::ConstPtr& msg) {
        path_ = *msg;
    }

    void odomCallback(const nav_msgs::Odometry::ConstPtr& msg) {
        if (path_.poses.empty()) return;

        double cx = msg->pose.pose.position.x;
        double cy = msg->pose.pose.position.y;
        double cz = msg->pose.pose.position.z;

        // 提取当前 Yaw
        tf2::Quaternion q(msg->pose.pose.orientation.x, msg->pose.pose.orientation.y, 
                          msg->pose.pose.orientation.z, msg->pose.pose.orientation.w);
        tf2::Matrix3x3 m(q);
        double roll, pitch, current_yaw;
        m.getRPY(roll, pitch, current_yaw);

        // 1. 寻找前视点 (Look-ahead Point)
        double min_dist = 1e9;
        int target_idx = 0;
        for (size_t i = 0; i < path_.poses.size(); ++i) {
            double dx = path_.poses[i].pose.position.x - cx;
            double dy = path_.poses[i].pose.position.y - cy;
            double dist = sqrt(dx*dx + dy*dy);
            
            // 找到距离大于前视距离 (L_d = 0.5m) 的最近点
            if (dist > 0.5 && dist < min_dist) {
                min_dist = dist;
                target_idx = i;
            }
        }

        double tx = path_.poses[target_idx].pose.position.x;
        double ty = path_.poses[target_idx].pose.position.y;
        double tz = path_.poses[target_idx].pose.position.z;

        // 2. 转换到局部坐标系计算横向误差
        double dx = tx - cx;
        double dy = ty - cy;
        double local_y = -sin(current_yaw) * dx + cos(current_yaw) * dy;
        double local_x =  cos(current_yaw) * dx + sin(current_yaw) * dy;

        // 3. 计算控制输出
        geometry_msgs::Twist cmd;
        geometry_msgs::Vector3 posture_cmd;

        double v_x = 0.15; // 恒定爬楼爬行速度
        double L_d2 = local_x * local_x + local_y * local_y;
        
        if (L_d2 > 0.01) {
            cmd.angular.z = (2 * v_x * local_y) / L_d2; // Pure Pursuit 曲率公式
        }
        cmd.linear.x = v_x;

        // 3D 姿态控制：计算目标 Pitch 角 (基于当前点到前视点的 Z 轴落差)
        double expected_pitch = atan2(tz - cz, sqrt(dx*dx + dy*dy));
        
        posture_cmd.x = 0; // Roll
        posture_cmd.y = expected_pitch; // 发送期望 Pitch 角
        posture_cmd.z = tz; // 发送期望机身绝对高度

        cmd_pub_.publish(cmd);
        posture_pub_.publish(posture_cmd);
    }

    ros::Subscriber odom_sub_, path_sub_;
    ros::Publisher cmd_pub_, posture_pub_;
    nav_msgs::Path path_;
};

int main(int argc, char** argv) {
    ros::init(argc, argv, "pure_pursuit_3d");
    ros::NodeHandle nh;
    PurePursuit3D pp3d(nh);
    ros::spin();
    return 0;
}