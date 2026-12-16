# Pluggable memory-pool backends. Each is dlopened at runtime and compiled
# against the backend contract alone, which is why they stay separate shared
# objects while everything that plans and executes a step is one.
add_library(
  localmotion_backend_mock
  SHARED
  mock/src/backend_mock.c
)
target_include_directories(
  localmotion_backend_mock
  PUBLIC
    $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/../include>
    $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/mock/include>
    $<INSTALL_INTERFACE:localmotion/include>
)
target_compile_definitions(
  localmotion_backend_mock PRIVATE LOCALMOTION_BACKEND_MOCK_BUILDING
)
target_link_libraries(
  localmotion_backend_mock
  PRIVATE Threads::Threads localmotion_build_options
)
set_target_properties(
  localmotion_backend_mock
  PROPERTIES
    OUTPUT_NAME localmotion_backend_mock
    VERSION ${PROJECT_VERSION}
    SOVERSION 0
)

install(
  TARGETS localmotion_backend_mock
  LIBRARY DESTINATION localmotion/lib
  RUNTIME DESTINATION localmotion/lib
)
install(
  FILES mock/include/localmotion/backend_mock.h
  DESTINATION localmotion/include/localmotion
)

# Which provider backends to build. "auto" builds every provider whose
# toolchain is installed; a semicolon list names them explicitly, for example
# -DLOCALMOTION_BACKENDS=cuda or, through pip,
# --config-settings=cmake.define.LOCALMOTION_BACKENDS=cuda. The mock backend
# is always built. A named provider whose toolchain is missing fails the
# configure step instead of silently disappearing.
set(LOCALMOTION_BACKENDS "auto" CACHE STRING "Provider backends to build: auto, or a list such as cuda")

set(localmotion_known_backends cuda)
if(LOCALMOTION_CPU_ONLY)
  if(NOT LOCALMOTION_BACKENDS STREQUAL "auto" AND NOT LOCALMOTION_BACKENDS STREQUAL "")
    message(FATAL_ERROR "LOCALMOTION_CPU_ONLY conflicts with requested provider backends")
  endif()
  set(localmotion_requested_backends "")
elseif(LOCALMOTION_BACKENDS STREQUAL "auto")
  set(localmotion_requested_backends "")
  find_package(CUDAToolkit QUIET)
  if(CUDAToolkit_FOUND)
    list(APPEND localmotion_requested_backends cuda)
  endif()
  if(NOT localmotion_requested_backends)
    message(STATUS "No provider toolchain found; building the mock backend only")
  endif()
else()
  set(localmotion_requested_backends ${LOCALMOTION_BACKENDS})
  foreach(backend IN LISTS localmotion_requested_backends)
    if(NOT backend IN_LIST localmotion_known_backends)
      message(FATAL_ERROR "Unknown backend '${backend}'; known: ${localmotion_known_backends}")
    endif()
  endforeach()
endif()
message(STATUS "LocalMotion backends: mock ${localmotion_requested_backends}")

if("cuda" IN_LIST localmotion_requested_backends)
  find_package(CUDAToolkit REQUIRED)
  if(CUDAToolkit_FOUND)
    find_library(
      LOCALMOTION_NVML_LIBRARY
      NAMES nvidia-ml libnvidia-ml.so.1
      REQUIRED
    )
    add_library(
      localmotion_backend_cuda
      SHARED
      cuda/src/backend_cuda.c
      cuda/src/profiler_nvtx.c
    )
    target_include_directories(
      localmotion_backend_cuda
      PUBLIC
        $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/../include>
        $<INSTALL_INTERFACE:localmotion/include>
    )
    target_compile_definitions(
      localmotion_backend_cuda PRIVATE LOCALMOTION_BACKEND_CUDA_BUILDING
    )
    target_link_libraries(
      localmotion_backend_cuda
      PRIVATE
        CUDA::cuda_driver
        CUDA::nvtx3
        ${LOCALMOTION_NVML_LIBRARY}
        Threads::Threads
        localmotion_build_options
    )
    set_target_properties(
      localmotion_backend_cuda
      PROPERTIES
        OUTPUT_NAME localmotion_backend_cuda
        VERSION ${PROJECT_VERSION}
        SOVERSION 0
    )
    install(
      TARGETS localmotion_backend_cuda
      LIBRARY DESTINATION localmotion/lib
      RUNTIME DESTINATION localmotion/lib
    )

    # Isolate optional profiling from the allocator's binary identity. Only
    # workers requesting NVML sampling load this library.
    find_path(
      LOCALMOTION_NVTX_COUNTERS_INCLUDE nvtx3/nvToolsExtCounters.h
      PATHS ${CUDAToolkit_INCLUDE_DIRS} NO_DEFAULT_PATH
    )
    if(LOCALMOTION_NVTX_COUNTERS_INCLUDE)
      add_library(localmotion_nvlink SHARED cuda/src/profiler_nvlink.cpp)
      target_link_libraries(
        localmotion_nvlink
        PRIVATE CUDA::nvtx3 ${LOCALMOTION_NVML_LIBRARY}
                Threads::Threads localmotion_build_options
      )
      install(TARGETS localmotion_nvlink LIBRARY DESTINATION localmotion/lib)
    endif()
  endif()
endif()
