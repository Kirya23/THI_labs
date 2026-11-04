cmake_minimum_required(VERSION 3.10.0)
project(THI_lab2 VERSION 0.1.0 LANGUAGES C CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

find_package(OpenMP REQUIRED)

add_executable(THI_lab2 main.cpp image.cpp)
target_link_libraries(THI_lab2 PRIVATE OpenMP::OpenMP_CXX)
target_link_options(THI_lab2 PRIVATE -static-libgcc -static-libstdc++)
