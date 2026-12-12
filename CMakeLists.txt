cmake_minimum_required(VERSION 3.15)
project(quant_cpp CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

add_library(quantlib
    discount_factor.cpp
    numerical_integration.cpp
    hull_white.cpp
)
target_include_directories(quantlib PUBLIC ${CMAKE_CURRENT_SOURCE_DIR})

add_executable(test_discount_factor test_discount_factor.cpp)
target_link_libraries(test_discount_factor PRIVATE quantlib)

add_executable(test_numerical_integration test_numerical_integration.cpp)
target_link_libraries(test_numerical_integration PRIVATE quantlib)

add_executable(test_hull_white test_hull_white.cpp)
target_link_libraries(test_hull_white PRIVATE quantlib)

enable_testing()
add_test(NAME discount_factor COMMAND test_discount_factor)
add_test(NAME numerical_integration COMMAND test_numerical_integration)
add_test(NAME hull_white COMMAND test_hull_white)
