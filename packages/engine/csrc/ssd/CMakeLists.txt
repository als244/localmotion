if(NOT CMAKE_SYSTEM_NAME STREQUAL "Linux")
  message(STATUS "LocalMotion SSD extension: requires Linux direct I/O")
  return()
endif()

add_library(localmotion_ssd SHARED pool.c lane.c lane_io.c library.c rows.c)
target_link_libraries(
  localmotion_ssd PRIVATE localmotion Threads::Threads localmotion_build_options
)
set_target_properties(
  localmotion_ssd PROPERTIES VERSION ${PROJECT_VERSION} SOVERSION 0
)
install(TARGETS localmotion_ssd LIBRARY DESTINATION localmotion/lib)
