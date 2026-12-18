cmake_minimum_required(VERSION 3.15)
project(depth_anything_v2_bsnnrt VERSION 1.0.0 LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release CACHE STRING "Build type" FORCE)
endif()

set(DEVICE "C1200" CACHE STRING "Target device: A1000B or C1200")
set_property(CACHE DEVICE PROPERTY STRINGS A1000B C1200)
set(BSNNRT_ROOT "" CACHE PATH "BSNNRT SDK root containing include/bsnn.h and lib*/libbsnnrt.so")

# OpenCV discovery
find_package(OpenCV QUIET)
if(NOT OpenCV_FOUND)
  if(DEFINED ENV{SDKTARGETSYSROOT} AND EXISTS "$ENV{SDKTARGETSYSROOT}/usr/lib/aarch64-linux-gnu/cmake/opencv4")
    set(OpenCV_DIR "$ENV{SDKTARGETSYSROOT}/usr/lib/aarch64-linux-gnu/cmake/opencv4" CACHE PATH "SDK OpenCV directory" FORCE)
  elseif(CMAKE_SYSROOT AND EXISTS "${CMAKE_SYSROOT}/usr/lib/aarch64-linux-gnu/cmake/opencv4")
    set(OpenCV_DIR "${CMAKE_SYSROOT}/usr/lib/aarch64-linux-gnu/cmake/opencv4" CACHE PATH "SDK OpenCV directory" FORCE)
  else()
    set(OpenCV_DIR "/opt/bstos/linux-23/sysroots/aarch64-bst-linux/usr/share/OpenCV" CACHE PATH "A1000 OpenCV directory" FORCE)
  endif()
  find_package(OpenCV REQUIRED)
endif()

# BSNNRT (libbsnnrt.so + bsnn.h) discovery
set(_BSNNRT_INCLUDE_HINTS)
set(_BSNNRT_LIBRARY_HINTS)
if(BSNNRT_ROOT)
  list(APPEND _BSNNRT_INCLUDE_HINTS "${BSNNRT_ROOT}/include" "${BSNNRT_ROOT}/usr/include")
  list(APPEND _BSNNRT_LIBRARY_HINTS "${BSNNRT_ROOT}/lib" "${BSNNRT_ROOT}/lib64"
       "${BSNNRT_ROOT}/usr/lib" "${BSNNRT_ROOT}/usr/lib64")
endif()
if(DEFINED ENV{SDKTARGETSYSROOT})
  list(APPEND _BSNNRT_INCLUDE_HINTS
       "$ENV{SDKTARGETSYSROOT}/userdata/new_bsnn/include"
       "$ENV{SDKTARGETSYSROOT}/usr/include")
  list(APPEND _BSNNRT_LIBRARY_HINTS
       "$ENV{SDKTARGETSYSROOT}/usr/lib"
       "$ENV{SDKTARGETSYSROOT}/usr/lib/aarch64-linux-gnu"
       "$ENV{SDKTARGETSYSROOT}/userdata/new_bsnn/lib")
endif()
list(APPEND _BSNNRT_INCLUDE_HINTS
     "${CMAKE_CURRENT_SOURCE_DIR}/usr/include"
     "/userdata/new_bsnn/include"
     "/usr/include")
list(APPEND _BSNNRT_LIBRARY_HINTS
     "${CMAKE_CURRENT_SOURCE_DIR}/usr/lib64"
     "/usr/lib"
     "/usr/lib/aarch64-linux-gnu"
     "/userdata/new_bsnn/lib")

find_path(BSNNRT_INCLUDE_DIR NAMES bsnn.h HINTS ${_BSNNRT_INCLUDE_HINTS})
find_library(BSNNRT_LIBRARY NAMES bsnnrt HINTS ${_BSNNRT_LIBRARY_HINTS})
if(NOT BSNNRT_INCLUDE_DIR OR NOT BSNNRT_LIBRARY)
  message(FATAL_ERROR
    "BSNNRT SDK not found. Set -DBSNNRT_ROOT=<path>; expected include/bsnn.h and lib/libbsnnrt.so.")
endif()

message(STATUS "Device: ${DEVICE}")
message(STATUS "BSNNRT include: ${BSNNRT_INCLUDE_DIR}")
message(STATUS "BSNNRT library: ${BSNNRT_LIBRARY}")
message(STATUS "OpenCV include: ${OpenCV_INCLUDE_DIRS}")

file(GLOB sources CONFIGURE_DEPENDS "${CMAKE_CURRENT_SOURCE_DIR}/src/*.cpp")
add_executable(depth_anything_v2_app ${sources})

target_include_directories(depth_anything_v2_app PRIVATE ${BSNNRT_INCLUDE_DIR} ${OpenCV_INCLUDE_DIRS})
target_compile_options(depth_anything_v2_app PRIVATE $<$<CONFIG:Release>:-O3>)
target_link_libraries(depth_anything_v2_app PRIVATE ${OpenCV_LIBS} ${BSNNRT_LIBRARY} pthread)
target_link_options(depth_anything_v2_app PRIVATE $<$<CONFIG:Release>:-s>)

if(DEFINED ENV{SDKTARGETSYSROOT})
  target_link_options(depth_anything_v2_app PRIVATE
    -L$ENV{SDKTARGETSYSROOT}/usr/lib/aarch64-linux-gnu/atlas
    -L$ENV{SDKTARGETSYSROOT}/usr/lib/aarch64-linux-gnu/blas
    -L$ENV{SDKTARGETSYSROOT}/usr/lib/aarch64-linux-gnu/lapack
    -L$ENV{SDKTARGETSYSROOT}/usr/lib/aarch64-linux-gnu
    -L$ENV{SDKTARGETSYSROOT}/lib
    -Wl,-rpath-link,$ENV{SDKTARGETSYSROOT}/usr/lib/aarch64-linux-gnu
    -Wl,-rpath-link,$ENV{SDKTARGETSYSROOT}/usr/lib/aarch64-linux-gnu/atlas
    -Wl,-rpath-link,$ENV{SDKTARGETSYSROOT}/usr/lib/aarch64-linux-gnu/blas
    -Wl,-rpath-link,$ENV{SDKTARGETSYSROOT}/usr/lib/aarch64-linux-gnu/lapack
    -Wl,-rpath-link,$ENV{SDKTARGETSYSROOT}/lib)
  target_link_libraries(depth_anything_v2_app PRIVATE blas lapack cblas arpack superlu)
endif()

string(TOLOWER "${DEVICE}" _DEV_LOWER)
if(_DEV_LOWER MATCHES "^a1000")
  set(_TARGET_SUFFIX "a1000")
else()
  set(_TARGET_SUFFIX "c1200")
endif()
set_target_properties(depth_anything_v2_app PROPERTIES OUTPUT_NAME "depth_anything_v2-${_TARGET_SUFFIX}")
install(TARGETS depth_anything_v2_app DESTINATION "${CMAKE_CURRENT_SOURCE_DIR}/../prebuild")
