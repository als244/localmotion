add_executable(localmotion_build_canary build_canary.c)
target_link_libraries(localmotion_build_canary PRIVATE localmotion_build_options)
add_test(NAME localmotion_build_canary COMMAND localmotion_build_canary)

if(TARGET localmotion_ssd)
  add_executable(localmotion_ssd_canary ssd_canary.c)
  target_include_directories(localmotion_ssd_canary PRIVATE ${PROJECT_SOURCE_DIR}/csrc/include)
  target_link_libraries(localmotion_ssd_canary PRIVATE ${CMAKE_DL_LIBS} localmotion_build_options)
  target_link_options(localmotion_ssd_canary PRIVATE
    "-Wl,--export-dynamic-symbol=fallocate" "-Wl,--export-dynamic-symbol=pwrite")
  add_test(NAME localmotion_ssd_canary COMMAND localmotion_ssd_canary
    $<TARGET_FILE:localmotion_ssd> $<TARGET_FILE:localmotion_backend_mock> ${PROJECT_BINARY_DIR})
  set_tests_properties(localmotion_ssd_canary PROPERTIES TIMEOUT 30 LABELS "ssd")
  if(TARGET localmotion_backend_cuda)
    add_test(NAME localmotion_ssd_canary_cuda COMMAND localmotion_ssd_canary
      $<TARGET_FILE:localmotion_ssd> $<TARGET_FILE:localmotion_backend_cuda> ${PROJECT_BINARY_DIR})
    set_tests_properties(localmotion_ssd_canary_cuda PROPERTIES TIMEOUT 30 LABELS "ssd;cuda")
  endif()
endif()

if(TARGET localmotion_pytorch)
  add_executable(localmotion_abi_sizes_canary abi_sizes_canary.c)
  target_include_directories(
    localmotion_abi_sizes_canary
    PRIVATE
      ${PROJECT_SOURCE_DIR}/csrc/include
      ${PROJECT_SOURCE_DIR}/csrc/adapter/pytorch/include
  )
  target_link_libraries(
    localmotion_abi_sizes_canary PRIVATE localmotion_build_options
  )
endif()

add_executable(
  localmotion_backend_contract_canary backends/backend_contract_canary.c
)
target_include_directories(
  localmotion_backend_contract_canary PRIVATE ${PROJECT_SOURCE_DIR}/csrc/include
)
target_link_libraries(
  localmotion_backend_contract_canary
  PRIVATE ${CMAKE_DL_LIBS} localmotion_build_options
)
add_test(
  NAME localmotion_backend_contract_canary
  COMMAND localmotion_backend_contract_canary $<TARGET_FILE:localmotion_backend_mock>
)
# The value-wait sequence blocks until a word arrives, so a backend that stops
# honouring it hangs here rather than failing. Bound it.
set_tests_properties(localmotion_backend_contract_canary PROPERTIES TIMEOUT 30)

# A stream is an ordered queue and a value wait is a wait -- the two properties
# a backend can pass every other check without having. Driven through the table
# alone, so the same canary answers for the mock and for a real driver.
add_executable(
  localmotion_stream_ordering_canary backends/stream_ordering_canary.c
)
target_include_directories(
  localmotion_stream_ordering_canary PRIVATE ${PROJECT_SOURCE_DIR}/csrc/include
)
target_link_libraries(
  localmotion_stream_ordering_canary
  PRIVATE ${CMAKE_DL_LIBS} localmotion_build_options
)
add_test(
  NAME localmotion_stream_ordering_canary
  COMMAND localmotion_stream_ordering_canary $<TARGET_FILE:localmotion_backend_mock>
)
set_tests_properties(localmotion_stream_ordering_canary PROPERTIES TIMEOUT 30)
if(TARGET localmotion_backend_cuda)
  add_test(
    NAME localmotion_stream_ordering_canary_cuda
    COMMAND
      localmotion_stream_ordering_canary $<TARGET_FILE:localmotion_backend_cuda>
  )
  set_tests_properties(
    localmotion_stream_ordering_canary_cuda PROPERTIES LABELS "cuda" TIMEOUT 30
  )
endif()

add_executable(localmotion_simulator_canary simulator/simulator_canary.c)
target_link_libraries(
  localmotion_simulator_canary
  PRIVATE localmotion localmotion_build_options
)
add_test(NAME localmotion_simulator_canary COMMAND localmotion_simulator_canary)

add_executable(
  localmotion_pressurefit_canary
  planner/search/algorithms/pressurefit/pressurefit_canary.c
)
target_link_libraries(
  localmotion_pressurefit_canary
  PRIVATE localmotion localmotion_build_options
)
add_test(
  NAME localmotion_pressurefit_canary
  COMMAND localmotion_pressurefit_canary
)

add_executable(
  localmotion_pressurefit_score_canary
  planner/search/algorithms/pressurefit/score_canary.c
  ${PROJECT_SOURCE_DIR}/csrc/src/planner/search/algorithms/pressurefit/residency/cuts.c
  ${PROJECT_SOURCE_DIR}/csrc/src/planner/search/algorithms/pressurefit/residency/lists.c
)
target_include_directories(localmotion_pressurefit_score_canary PRIVATE
  ${PROJECT_SOURCE_DIR}/csrc/include ${PROJECT_SOURCE_DIR}/csrc/src)
target_link_libraries(localmotion_pressurefit_score_canary PRIVATE localmotion_build_options)
add_test(NAME localmotion_pressurefit_score_canary COMMAND localmotion_pressurefit_score_canary)

add_executable(localmotion_runtime_canary runtime/runtime_canary.c)
target_link_libraries(
  localmotion_runtime_canary
  PRIVATE
    localmotion
    localmotion_backend_mock
    localmotion_build_options
)
add_test(NAME localmotion_runtime_canary COMMAND localmotion_runtime_canary)

add_executable(localmotion_runtime_plan_canary runtime/runtime_plan_canary.c)
target_link_libraries(
  localmotion_runtime_plan_canary
  PRIVATE
    localmotion
    localmotion_backend_mock
    localmotion_build_options
    Threads::Threads
)
add_test(NAME localmotion_runtime_plan_canary COMMAND localmotion_runtime_plan_canary)

add_executable(
  localmotion_memory_pool_canary
  runtime/memory_pool_canary.c
  ${PROJECT_SOURCE_DIR}/csrc/src/runtime/memory/memory_pool/memory.c
  ${PROJECT_SOURCE_DIR}/csrc/src/runtime/numa.c
  ${PROJECT_SOURCE_DIR}/csrc/src/runtime/memory/memory_pool/records.c
  ${PROJECT_SOURCE_DIR}/csrc/src/runtime/memory/memory_pool/locks.c
  ${PROJECT_SOURCE_DIR}/csrc/src/runtime/memory/memory_pool/leases.c
  ${PROJECT_SOURCE_DIR}/csrc/src/runtime/memory/memory_pool/causal.c
  ${PROJECT_SOURCE_DIR}/csrc/src/runtime/memory/ranges.c
)
target_include_directories(
  localmotion_memory_pool_canary
  PRIVATE
    ${PROJECT_SOURCE_DIR}/csrc/include
    ${PROJECT_SOURCE_DIR}/csrc/src/runtime
)
target_compile_definitions(localmotion_memory_pool_canary PRIVATE LOCALMOTION_BUILDING)
target_link_libraries(
  localmotion_memory_pool_canary
  PRIVATE localmotion_build_options Threads::Threads
)
add_test(NAME localmotion_memory_pool_canary COMMAND localmotion_memory_pool_canary)

add_executable(localmotion_fixed_layout_canary runtime/fixed_layout_canary.c)
target_link_libraries(
  localmotion_fixed_layout_canary
  PRIVATE
    localmotion
    localmotion_backend_mock
    localmotion_build_options
    Threads::Threads
)
add_test(NAME localmotion_fixed_layout_canary COMMAND localmotion_fixed_layout_canary)
set_tests_properties(localmotion_fixed_layout_canary PROPERTIES TIMEOUT 10)

add_executable(localmotion_task_completion_canary runtime/task_completion_canary.c)
target_link_libraries(localmotion_task_completion_canary PRIVATE
  localmotion localmotion_backend_mock localmotion_build_options Threads::Threads)
add_test(NAME localmotion_task_completion_canary COMMAND localmotion_task_completion_canary)
set_tests_properties(localmotion_task_completion_canary PROPERTIES TIMEOUT 10)

add_executable(localmotion_collective_order_canary runtime/collective_order_canary.c)
target_link_libraries(localmotion_collective_order_canary PRIVATE
  localmotion localmotion_backend_mock localmotion_build_options Threads::Threads)
add_test(NAME localmotion_collective_order_canary COMMAND localmotion_collective_order_canary)
set_tests_properties(localmotion_collective_order_canary PROPERTIES TIMEOUT 10)

add_executable(localmotion_spill_view_canary runtime/spill_view_canary.c)
target_link_libraries(localmotion_spill_view_canary PRIVATE
  localmotion localmotion_backend_mock localmotion_build_options Threads::Threads)
add_test(NAME localmotion_spill_view_canary COMMAND localmotion_spill_view_canary)
set_tests_properties(localmotion_spill_view_canary PROPERTIES TIMEOUT 10)

add_executable(
  localmotion_admission_replay_canary
  runtime/admission_replay_canary.c
)
target_include_directories(
  localmotion_admission_replay_canary
  PRIVATE ${PROJECT_SOURCE_DIR}/csrc/include
)
target_link_libraries(
  localmotion_admission_replay_canary
  PRIVATE localmotion localmotion_build_options
)
add_test(
  NAME localmotion_admission_replay_canary
  COMMAND localmotion_admission_replay_canary
)

foreach(runtime_test IN ITEMS abandon blocking calibration completion failure telemetry transitions object_io)
  add_executable(
    localmotion_runtime_${runtime_test}_canary
    runtime/runtime_${runtime_test}_canary.c
  )
  target_link_libraries(
    localmotion_runtime_${runtime_test}_canary
    PRIVATE
      localmotion
      localmotion_backend_mock
      localmotion_build_options
      Threads::Threads
  )
  add_test(
    NAME localmotion_runtime_${runtime_test}_canary
    COMMAND localmotion_runtime_${runtime_test}_canary
  )
endforeach()
target_include_directories(
  localmotion_runtime_transitions_canary
  PRIVATE ${PROJECT_SOURCE_DIR}/csrc/src/runtime
)
# The blocking canary drives a pool's own release accounting, which is the
# state a waiting allocator watches and is not public.
target_include_directories(
  localmotion_runtime_blocking_canary
  PRIVATE ${PROJECT_SOURCE_DIR}/csrc/src/runtime
)

add_executable(
  localmotion_transfer_queue_canary
  runtime/transfer_queue_canary.c
  ${PROJECT_SOURCE_DIR}/csrc/src/runtime/transfers/transfer_queue.c
)
target_include_directories(
  localmotion_transfer_queue_canary
  PRIVATE
    ${PROJECT_SOURCE_DIR}/csrc/include
    ${PROJECT_SOURCE_DIR}/csrc/src/runtime
)
target_compile_definitions(localmotion_transfer_queue_canary PRIVATE LOCALMOTION_BUILDING)
target_link_libraries(
  localmotion_transfer_queue_canary
  PRIVATE localmotion_build_options Threads::Threads
)
add_test(NAME localmotion_transfer_queue_canary COMMAND localmotion_transfer_queue_canary)
set_tests_properties(
  localmotion_runtime_completion_canary
  localmotion_runtime_failure_canary
  localmotion_runtime_telemetry_canary
  PROPERTIES TIMEOUT 10
)

# The network canaries need the network extension, which builds only where
# ibverbs is found; a machine without verbs registers neither.
if(TARGET localmotion_network)
  # A pool whose memory is on another machine. Labelled `network`, which at
  # this stage means "a daemon is reachable" -- the canary skips without one,
  # and the label is what keeps it out of the default suite.
  add_executable(localmotion_remote_pool_canary network/remote_pool_canary.c)
  target_link_libraries(
    localmotion_remote_pool_canary
    PRIVATE localmotion localmotion_backend_mock localmotion_build_options
  )
  add_test(NAME localmotion_remote_pool_canary COMMAND localmotion_remote_pool_canary)

  # Bytes actually crossing the link. Needs the runtime's internals to reach a
  # route's lane, which is what it exists to drive.
  add_executable(localmotion_remote_transfer_canary network/remote_transfer_canary.c)
  target_include_directories(
    localmotion_remote_transfer_canary
    PRIVATE ${LOCALMOTION_VERBS_INCLUDE_DIR}
  )
  target_link_libraries(
    localmotion_remote_transfer_canary
    PRIVATE localmotion localmotion_backend_mock localmotion_build_options
  )
  add_test(
    NAME localmotion_remote_transfer_canary
    COMMAND localmotion_remote_transfer_canary
  )

  set_tests_properties(
    localmotion_remote_pool_canary
    localmotion_remote_transfer_canary
    PROPERTIES
      LABELS "network"
      TIMEOUT 60
      ENVIRONMENT
        "LOCALMOTION_NETWORK_LIBRARY=$<TARGET_FILE:localmotion_network>"
  )
endif()

if(TARGET localmotion_backend_cuda)
  add_executable(localmotion_cuda_backend_canary runtime/cuda_backend_canary.c)
  target_link_libraries(
    localmotion_cuda_backend_canary
    PRIVATE
      localmotion
      localmotion_backend_cuda
      localmotion_build_options
  )
  add_test(NAME localmotion_cuda_backend_canary COMMAND localmotion_cuda_backend_canary)
  set_tests_properties(localmotion_cuda_backend_canary PROPERTIES LABELS "cuda")
endif()

# The adapter's C entry points against the mock backend, loaded by path the
# way the frontend loads a provider. Needs no accelerator and no libtorch; the
# storage operators are the Python canaries' to cover.
if(TARGET localmotion_pytorch)
  add_library(localmotion_test_physical_backend SHARED adapter/physical_backend.c)
  target_link_libraries(localmotion_test_physical_backend
    PRIVATE localmotion_backend_mock localmotion_build_options)
  add_executable(localmotion_spill_probe_canary adapter/spill_probe_canary.c)
  target_include_directories(localmotion_spill_probe_canary
    PRIVATE ${PROJECT_SOURCE_DIR}/csrc/adapter/pytorch/include)
  target_link_libraries(localmotion_spill_probe_canary
    PRIVATE localmotion_pytorch localmotion localmotion_build_options)
  add_test(NAME localmotion_spill_probe_canary
    COMMAND localmotion_spill_probe_canary $<TARGET_FILE:localmotion_backend_mock>)
  set_tests_properties(localmotion_spill_probe_canary PROPERTIES TIMEOUT 30)
  if(TARGET localmotion_ssd)
    add_test(NAME localmotion_spill_probe_ssd_canary
      COMMAND localmotion_spill_probe_canary $<TARGET_FILE:localmotion_backend_mock>
        $<TARGET_FILE:localmotion_ssd> ${PROJECT_BINARY_DIR})
    set_tests_properties(localmotion_spill_probe_ssd_canary PROPERTIES TIMEOUT 30)
  endif()
  add_executable(localmotion_external_baseline_canary adapter/external_baseline_canary.c)
  add_executable(localmotion_pool_admission_canary adapter/pool_admission_canary.c)
  target_include_directories(localmotion_pool_admission_canary
    PRIVATE ${PROJECT_SOURCE_DIR}/csrc/adapter/pytorch/include)
  target_link_libraries(localmotion_pool_admission_canary
    PRIVATE localmotion_pytorch localmotion ${CMAKE_DL_LIBS} localmotion_build_options)
  foreach(mode RANGE 0 4)
    add_test(NAME localmotion_pool_admission_${mode}
      COMMAND localmotion_pool_admission_canary $<TARGET_FILE:localmotion_test_physical_backend> ${mode})
    set_tests_properties(localmotion_pool_admission_${mode} PROPERTIES TIMEOUT 30)
  endforeach()
  target_include_directories(localmotion_external_baseline_canary
    PRIVATE ${PROJECT_SOURCE_DIR}/csrc/adapter/pytorch/include)
  target_link_libraries(localmotion_external_baseline_canary
    PRIVATE localmotion_pytorch localmotion ${CMAKE_DL_LIBS} localmotion_build_options)
  foreach(floor IN ITEMS 0 2097152 16777216 15728657)
    foreach(strict IN ITEMS 0 1)
      add_test(NAME localmotion_external_baseline_${floor}_${strict}
        COMMAND localmotion_external_baseline_canary
          $<TARGET_FILE:localmotion_test_physical_backend> ${floor} ${strict})
      set_tests_properties(localmotion_external_baseline_${floor}_${strict}
        PROPERTIES TIMEOUT 30)
    endforeach()
  endforeach()
  add_executable(
    localmotion_pytorch_adapter_canary adapter/pytorch_adapter_canary.c
  )
  target_include_directories(
    localmotion_pytorch_adapter_canary
    PRIVATE
      ${PROJECT_SOURCE_DIR}/csrc/adapter/pytorch/include
      ${CMAKE_CURRENT_SOURCE_DIR}/runtime
  )
  target_link_libraries(
    localmotion_pytorch_adapter_canary
    PRIVATE
      localmotion_pytorch
      localmotion
      localmotion_backend_mock
      localmotion_build_options
      Threads::Threads
  )
  add_test(
    NAME localmotion_pytorch_adapter_canary
    COMMAND
      localmotion_pytorch_adapter_canary $<TARGET_FILE:localmotion_backend_mock>
  )
  set_tests_properties(
    localmotion_pytorch_adapter_canary PROPERTIES TIMEOUT 30
  )
  # The extension library the canary loads through the adapter, where the
  # network extension is built; a build without verbs has none, and the
  # canary bootstraps without one.
  if(TARGET localmotion_network)
    set_tests_properties(
      localmotion_pytorch_adapter_canary
      PROPERTIES
        ENVIRONMENT
          "LOCALMOTION_NETWORK_LIBRARY=$<TARGET_FILE:localmotion_network>"
    )
  endif()
endif()

# Host placement has no accelerator dependency; mock backends do not bind.
add_executable(localmotion_numa_canary runtime/numa_canary.c)
target_include_directories(localmotion_numa_canary PRIVATE ${PROJECT_SOURCE_DIR}/csrc/include)
target_link_libraries(localmotion_numa_canary PRIVATE localmotion_build_options)
add_test(NAME localmotion_numa_canary COMMAND localmotion_numa_canary)
set_tests_properties(localmotion_numa_canary PROPERTIES TIMEOUT 15)
