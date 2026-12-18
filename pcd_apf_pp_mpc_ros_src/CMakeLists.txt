cmake_minimum_required(VERSION 3.0.2)
project(stair_navigation)

set(CMAKE_CXX_STANDARD 14)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

# Compiler warnings
if(CMAKE_COMPILER_IS_GNUCXX OR CMAKE_CXX_COMPILER_ID MATCHES "Clang")
  add_compile_options(-Wall -Wextra -Wno-unused-parameter -O2)
endif()

# 1. 查找依赖的宏和软件包
find_package(catkin REQUIRED COMPONENTS
  roscpp
  rospy
  std_msgs
  geometry_msgs
  sensor_msgs
  nav_msgs
  visualization_msgs
  pcl_ros
  pcl_conversions
  octomap_ros
  octomap_msgs
)

# 2. 查找外部第三方库 (PCL 和 OctoMap)
find_package(PCL REQUIRED COMPONENTS 
  common 
  io 
  filters 
  features 
  kdtree 
  search
)

find_package(octomap REQUIRED)

# 3. 声明 Catkin 软件包
catkin_package(
  # INCLUDE_DIRS include
  # LIBRARIES stair_navigation
  CATKIN_DEPENDS roscpp rospy std_msgs geometry_msgs sensor_msgs nav_msgs visualization_msgs pcl_ros pcl_conversions octomap_ros octomap_msgs
  # DEPENDS PCL OCTOMAP
)

# 4. 设置头文件与库的包含路径
include_directories(
  include
  ${catkin_INCLUDE_DIRS}
  ${PCL_INCLUDE_DIRS}
  ${OCTOMAP_INCLUDE_DIRS}
)

link_directories(${PCL_LIBRARY_DIRS})
add_definitions(${PCL_DEFINITIONS})

# 5. 定义编译目标 (Target Executables)

# 阶段一升级版：带降采样、法线过滤及点云发布的航点记录节点
# 注：文件名包含空格，已添加双引号包裹以防 CMake 解析报错
add_executable(smart_waypoint_recorder "src/3D_Smart Waypoint Recorder.cpp")
target_link_libraries(smart_waypoint_recorder 
  ${catkin_LIBRARIES} 
  ${PCL_LIBRARIES}
)

# 阶段二：B/Catmull-Rom 样条平滑 3D 轨迹生成节点
add_executable(path_generator src/3D_Path_Generator.cpp)
target_link_libraries(path_generator 
  ${catkin_LIBRARIES}
)

# 阶段三升级版：3D 纯跟踪 + OctoMap 避障 + 安全陷阱防护（假障碍与悬崖边）控制节点
add_executable(safe_pure_pursuit_apf_3d src/3D_safe_pure_pursuit_apf.cpp)
target_link_libraries(safe_pure_pursuit_apf_3d 
  ${catkin_LIBRARIES} 
  ${PCL_LIBRARIES}
  ${OCTOMAP_LIBRARIES}
)


add_dependencies(smart_waypoint_recorder ${catkin_EXPORTED_TARGETS})
add_dependencies(path_generator ${catkin_EXPORTED_TARGETS})
add_dependencies(safe_pure_pursuit_apf_3d ${catkin_EXPORTED_TARGETS})