# The network extension library and the daemon that holds the far side.
#
# **Both are verbs-gated from Phase 4 on.** Until there was a lane, this
# library was a TCP client and linked libc alone, while only the daemon needed
# verbs; now the local side opens a queue pair too, so neither builds without
# them. `liblocalmotion` still links libc and nothing else, and still loads
# nothing: this is loaded one layer up, the way a backend is.
#
# A build without verbs produces neither, and a remote pool then fails where it
# is configured -- which is the right place, since the absence is a property of
# the machine rather than of the plan.
find_path(LOCALMOTION_VERBS_INCLUDE_DIR infiniband/verbs.h)
find_library(LOCALMOTION_VERBS_LIBRARY NAMES ibverbs)

if(NOT (LOCALMOTION_VERBS_INCLUDE_DIR AND LOCALMOTION_VERBS_LIBRARY))
  message(
    STATUS
    "LocalMotion network extension: skipped (no ibverbs headers or library)"
  )
  return()
endif()
message(STATUS "LocalMotion network extension: building (ibverbs found)")

add_library(
  localmotion_network
  SHARED
  src/control.c
  src/endpoint_verbs.c
  src/library.c
  src/remote_lane.c
  src/remote_lane_staging.c
  src/remote_lane_timeline.c
  src/remote_memory.c
  src/tuning.c
)
target_include_directories(
  localmotion_network
  PRIVATE
    $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/../include>
    ${LOCALMOTION_VERBS_INCLUDE_DIR}
)
# Whether this verbs library can register a dma-buf, which is how device
# memory reaches the NIC on the open NVIDIA kernel modules. Older libraries
# cannot, and the lane then registers plainly or stages; nothing else differs.
include(CheckSymbolExists)
set(CMAKE_REQUIRED_INCLUDES ${LOCALMOTION_VERBS_INCLUDE_DIR})
set(CMAKE_REQUIRED_LIBRARIES ${LOCALMOTION_VERBS_LIBRARY})
check_symbol_exists(
  ibv_reg_dmabuf_mr "infiniband/verbs.h" LOCALMOTION_HAVE_DMABUF_MR
)
unset(CMAKE_REQUIRED_INCLUDES)
unset(CMAKE_REQUIRED_LIBRARIES)
if(LOCALMOTION_HAVE_DMABUF_MR)
  target_compile_definitions(
    localmotion_network PRIVATE LOCALMOTION_HAVE_DMABUF_MR=1
  )
  message(STATUS "LocalMotion network extension: dma-buf registration available")
endif()
# Links the runtime as well as verbs, for one call: the way a lane reports a
# failure it found on a thread of its own.
#
# The dependency runs one way only -- `liblocalmotion` neither links nor loads
# this, which is the property that matters. Leaving it implicit did not work:
# the adapter opens this with RTLD_LOCAL, so the runtime's symbols are not in
# the namespace it resolves against, and the load failed with an undefined
# symbol that every other path happened to satisfy.
target_link_libraries(
  localmotion_network
  PRIVATE
    localmotion
    ${LOCALMOTION_VERBS_LIBRARY}
    localmotion_build_options
)
set_target_properties(
  localmotion_network
  PROPERTIES
    OUTPUT_NAME localmotion_network
    VERSION ${PROJECT_VERSION}
    SOVERSION 0
)
install(
  TARGETS localmotion_network
  LIBRARY DESTINATION localmotion/lib
  RUNTIME DESTINATION localmotion/lib
)

# The daemon: the far side, linking verbs and libc and nothing of
# LocalMotion's. That is what lets it be copied to a peer as one source file
# and built there with no repo, no CMake and no toolchain match.
add_executable(localmotion_memory_daemon ../daemon/src/daemon.c)
target_include_directories(
  localmotion_memory_daemon PRIVATE ${LOCALMOTION_VERBS_INCLUDE_DIR}
)
target_link_libraries(
  localmotion_memory_daemon
  PRIVATE ${LOCALMOTION_VERBS_LIBRARY} Threads::Threads localmotion_build_options
)
install(TARGETS localmotion_memory_daemon RUNTIME DESTINATION localmotion/bin)
