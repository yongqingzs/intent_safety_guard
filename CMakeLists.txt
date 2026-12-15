cmake_minimum_required(VERSION 3.8)
project(intent_safety_guard)

if(POLICY CMP0144)
  cmake_policy(SET CMP0144 NEW)
endif()

if(NOT CMAKE_CXX_STANDARD)
  set(CMAKE_CXX_STANDARD 17)
endif()
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

if(CMAKE_COMPILER_IS_GNUCXX OR CMAKE_CXX_COMPILER_ID MATCHES "Clang")
  add_compile_options(-Wall -Wextra -Wpedantic)
endif()

find_package(ament_cmake REQUIRED)
find_package(rclcpp REQUIRED)
find_package(std_msgs REQUIRED)
find_package(sensor_msgs REQUIRED)
find_package(nav_msgs REQUIRED)
find_package(geometry_msgs REQUIRED)
find_package(diagnostic_msgs REQUIRED)
find_package(visualization_msgs REQUIRED)
find_package(vision_msgs REQUIRED)
find_package(pcl_conversions REQUIRED)
find_package(Eigen3 REQUIRED)

add_library(${PROJECT_NAME}_core INTERFACE)
target_include_directories(${PROJECT_NAME}_core INTERFACE
  $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
  $<INSTALL_INTERFACE:include>
)
target_link_libraries(${PROJECT_NAME}_core INTERFACE Eigen3::Eigen)

add_executable(safety_guard_node src/safety_guard_node.cpp)
target_link_libraries(safety_guard_node ${PROJECT_NAME}_core)
ament_target_dependencies(safety_guard_node
  rclcpp
  std_msgs
  sensor_msgs
  nav_msgs
  geometry_msgs
  diagnostic_msgs
  visualization_msgs
  vision_msgs
  pcl_conversions
)

install(TARGETS safety_guard_node
  DESTINATION lib/${PROJECT_NAME}
)

install(DIRECTORY include/
  DESTINATION include
)

install(DIRECTORY config launch
  DESTINATION share/${PROJECT_NAME}
)

if(BUILD_TESTING)
  enable_testing()
  add_executable(test_intent_safety_guard test/test_intent_safety_guard.cpp)
  target_link_libraries(test_intent_safety_guard ${PROJECT_NAME}_core)
  target_compile_options(test_intent_safety_guard PRIVATE -UNDEBUG)
  add_test(NAME intent_safety_guard COMMAND test_intent_safety_guard)
endif()

ament_package()
