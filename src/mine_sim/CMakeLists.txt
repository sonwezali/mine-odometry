cmake_minimum_required(VERSION 3.16)
project(mine_sim)

find_package(ament_cmake REQUIRED)

install(DIRECTORY config launch routes scripts worlds
  DESTINATION share/${PROJECT_NAME}
)

ament_package()
