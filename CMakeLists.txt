cmake_minimum_required(VERSION 3.10.0)
project(THI_lab3 VERSION 0.1.0 LANGUAGES C CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

set(CMAKE_CXX_FLAGS "-O3")
find_package(MPI REQUIRED)

add_executable(THI_lab3 main.cpp
    md5.cpp)

target_link_libraries(THI_lab3 PRIVATE MPI::MPI_CXX)