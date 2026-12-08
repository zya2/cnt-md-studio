cmake_minimum_required(VERSION 3.20)
project(cnt-md-studio CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

if(WIN32)
  add_compile_definitions(NOMINMAX WIN32_LEAN_AND_MEAN)
endif()
if(MSVC)
  add_compile_options(/utf-8)
endif()
if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release)
endif()

option(CNT_BUILD_GUI "Build the GUI application" ON)

find_package(OpenMP)

add_library(cnt_physics src/physics.cpp)
target_include_directories(cnt_physics PUBLIC src)
if(OpenMP_CXX_FOUND)
  target_link_libraries(cnt_physics PUBLIC OpenMP::OpenMP_CXX)
endif()
if(MSVC)
  target_compile_options(cnt_physics PRIVATE /utf-8 /W3)
else()
  target_compile_options(cnt_physics PRIVATE -Wall -Wextra)
endif()

include(FetchContent)
# OpenCL headers are fetched as a plain archive (no add_subdirectory): the
# upstream CMakeLists declares an old cmake_minimum_required that CMake 4
# rejects. Only the CL/ headers are needed.
set(OPENCL_HEADERS_DIR ${CMAKE_BINARY_DIR}/third_party/opencl-headers)
if(NOT EXISTS ${OPENCL_HEADERS_DIR}/CL/cl.h)
  file(DOWNLOAD
    https://github.com/KhronosGroup/OpenCL-Headers/archive/refs/tags/v2023.04.17.tar.gz
    ${CMAKE_BINARY_DIR}/opencl-headers.tar.gz
    STATUS opencl_dl_status)
  list(GET opencl_dl_status 0 opencl_dl_code)
  if(NOT opencl_dl_code EQUAL 0)
    message(FATAL_ERROR "OpenCL headers download failed: ${opencl_dl_status}")
  endif()
  file(ARCHIVE_EXTRACT INPUT ${CMAKE_BINARY_DIR}/opencl-headers.tar.gz
       DESTINATION ${CMAKE_BINARY_DIR}/third_party)
  file(RENAME ${CMAKE_BINARY_DIR}/third_party/OpenCL-Headers-2023.04.17
              ${OPENCL_HEADERS_DIR})
endif()
set(opencl_headers_SOURCE_DIR ${OPENCL_HEADERS_DIR})

add_executable(cnt-selftest tests/selftest.cpp src/md_engine.cpp src/opencl_engine.cpp)
target_compile_definitions(cnt-selftest PRIVATE CNT_SELFTEST_MAIN)
target_include_directories(cnt-selftest PRIVATE src ${opencl_headers_SOURCE_DIR})
target_link_libraries(cnt-selftest PRIVATE cnt_physics)
if(NOT WIN32)
  target_link_libraries(cnt-selftest PRIVATE ${CMAKE_DL_LIBS})
endif()

if(NOT CNT_BUILD_GUI)
  return()
endif()

set(GLFW_BUILD_DOCS OFF CACHE BOOL "" FORCE)
set(GLFW_BUILD_TESTS OFF CACHE BOOL "" FORCE)
set(GLFW_BUILD_EXAMPLES OFF CACHE BOOL "" FORCE)
FetchContent_Declare(glfw
  GIT_REPOSITORY https://github.com/glfw/glfw.git
  GIT_TAG 3.4
  GIT_SHALLOW TRUE)
FetchContent_MakeAvailable(glfw)

FetchContent_Declare(imgui
  GIT_REPOSITORY https://github.com/ocornut/imgui.git
  GIT_TAG v1.91.0
  GIT_SHALLOW TRUE)
FetchContent_MakeAvailable(imgui)

set(STB_DIR ${CMAKE_BINARY_DIR}/third_party)
file(MAKE_DIRECTORY ${STB_DIR})
if(NOT EXISTS ${STB_DIR}/stb_image_write.h)
  file(DOWNLOAD https://raw.githubusercontent.com/nothings/stb/master/stb_image_write.h
       ${STB_DIR}/stb_image_write.h
       STATUS stb_status)
endif()

add_library(imgui_lib
  ${imgui_SOURCE_DIR}/imgui.cpp
  ${imgui_SOURCE_DIR}/imgui_draw.cpp
  ${imgui_SOURCE_DIR}/imgui_tables.cpp
  ${imgui_SOURCE_DIR}/imgui_widgets.cpp
  ${imgui_SOURCE_DIR}/backends/imgui_impl_glfw.cpp
  ${imgui_SOURCE_DIR}/backends/imgui_impl_opengl3.cpp)
target_include_directories(imgui_lib PUBLIC ${imgui_SOURCE_DIR} ${imgui_SOURCE_DIR}/backends)
target_compile_definitions(imgui_lib PUBLIC GLFW_INCLUDE_NONE)
target_link_libraries(imgui_lib PUBLIC glfw)

if(WIN32)
  add_executable(cnt-md-studio WIN32
    src/main.cpp src/md_engine.cpp src/opencl_engine.cpp
    src/render.cpp src/gl_loader.cpp tests/selftest.cpp)
else()
  add_executable(cnt-md-studio
    src/main.cpp src/md_engine.cpp src/opencl_engine.cpp
    src/render.cpp src/gl_loader.cpp tests/selftest.cpp)
endif()
target_include_directories(cnt-md-studio PRIVATE
  src ${opencl_headers_SOURCE_DIR} ${STB_DIR})
target_link_libraries(cnt-md-studio PRIVATE cnt_physics imgui_lib glfw)
if(MSVC)
  target_compile_options(cnt-md-studio PRIVATE /utf-8 /W3)
  target_link_libraries(cnt-md-studio PRIVATE opengl32)
elseif(APPLE)
  target_link_libraries(cnt-md-studio PRIVATE "-framework OpenGL")
else()
  # All GL entry points are loaded at runtime; libGL is linked when present
  # but not required (e.g. Wayland/EGL-only environments).
  find_package(OpenGL)
  if(OpenGL_FOUND)
    target_link_libraries(cnt-md-studio PRIVATE OpenGL::GL)
  endif()
  target_link_libraries(cnt-md-studio PRIVATE ${CMAKE_DL_LIBS})
endif()
