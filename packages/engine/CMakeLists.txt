cmake_minimum_required(VERSION 3.25)
project(LocalMotion VERSION 0.1.0 LANGUAGES C CXX)

# An unnamed build type is no -O at all, and an unoptimized planner is
# several times slower at exactly the work this project measures. Default to
# the same type pyproject.toml builds the editable install with; naming one
# explicitly still wins.
if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
  set(
    CMAKE_BUILD_TYPE RelWithDebInfo
    CACHE STRING "Build type; RelWithDebInfo unless named otherwise" FORCE
  )
endif()

set(CMAKE_C_STANDARD 11)
set(CMAKE_C_STANDARD_REQUIRED ON)
set(CMAKE_C_EXTENSIONS OFF)
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
set(CMAKE_POSITION_INDEPENDENT_CODE ON)
set(CMAKE_C_VISIBILITY_PRESET hidden)
set(CMAKE_CXX_VISIBILITY_PRESET hidden)
set(CMAKE_VISIBILITY_INLINES_HIDDEN ON)

# Keep editable-build artifacts at one stable build-root location.  Installed
# wheels still place the same targets under localmotion/lib via install().
set(CMAKE_ARCHIVE_OUTPUT_DIRECTORY "${PROJECT_BINARY_DIR}")
set(CMAKE_LIBRARY_OUTPUT_DIRECTORY "${PROJECT_BINARY_DIR}")
set(CMAKE_RUNTIME_OUTPUT_DIRECTORY "${PROJECT_BINARY_DIR}")

include(CTest)
find_package(Threads REQUIRED)
option(
  LOCALMOTION_CPU_ONLY
  "Build the CPU planner and mock runtime without accelerator or PyTorch libraries"
  OFF
)

add_library(localmotion_build_options INTERFACE)
# The tree compiles as strict ISO C11, which hides POSIX threads unless asked
# for. Setting it here holds for every translation unit, so no header has to be
# included before any system header for pthreads to exist. Windows has no such
# switch and no such headers; see csrc/src/common/platform.h. Darwin also needs
# its extension declarations for logical CPU queries and anonymous mmap.
target_compile_definitions(
  localmotion_build_options
  INTERFACE $<$<NOT:$<PLATFORM_ID:Windows>>:_POSIX_C_SOURCE=200809L>
            $<$<PLATFORM_ID:Darwin>:_DARWIN_C_SOURCE>
)
target_compile_options(
  localmotion_build_options
  INTERFACE
    $<$<COMPILE_LANG_AND_ID:C,GNU,Clang>:-Wall;-Wextra;-Werror;-Wpedantic>
    $<$<COMPILE_LANG_AND_ID:CXX,GNU,Clang>:-Wall;-Wextra;-Werror;-Wpedantic>
)

# One library for planning and execution, plus the pluggable backends and
# the PyTorch adapter, which stay separate for the reasons csrc/CMakeLists.txt
# gives.
add_subdirectory(csrc)

# Native and framework integration canaries belong to the engine distribution.
get_filename_component(LOCALMOTION_REPOSITORY_ROOT "${PROJECT_SOURCE_DIR}/../.." ABSOLUTE)
if(BUILD_TESTING)
  add_subdirectory(tests/engine_tests/native)
  add_subdirectory(tests/engine_tests/integration)
endif()
