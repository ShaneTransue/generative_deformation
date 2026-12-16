cmake_minimum_required(VERSION 3.16)
project(perforation CXX)

add_library(perforation INTERFACE)
target_include_directories(perforation INTERFACE include)
target_compile_features(perforation INTERFACE cxx_std_17)

if(CMAKE_SOURCE_DIR STREQUAL PROJECT_SOURCE_DIR)
	if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
		set(CMAKE_BUILD_TYPE Release)
	endif()

	add_executable(bar example/bar.cpp)
	target_link_libraries(bar PRIVATE perforation)

	enable_testing()
	add_executable(check test/check.cpp)
	target_link_libraries(check PRIVATE perforation)
	add_test(NAME check COMMAND check)
endif()
