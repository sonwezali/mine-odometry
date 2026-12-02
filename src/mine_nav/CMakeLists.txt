cmake_minimum_required(VERSION 3.16)
project(mine_nav)

find_package(ament_cmake REQUIRED)

install(DIRECTORY config launch rviz
  DESTINATION share/${PROJECT_NAME}
)

ament_package()
