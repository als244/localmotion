#include "internal.h"

#include <ATen/ATen.h>
#include <torch/library.h>

namespace {

at::Tensor make_runtime_cpu_storage(
    const at::Tensor& dispatch,
    int64_t pool_id,
    int64_t target_address,
    int64_t object_id,
    int64_t size_bytes,
    int64_t data_offset
) {
  RangeGuard range_guard("localmotion.pytorch.storage_make_runtime_cpu");
  TORCH_CHECK(dispatch.device().is_cpu(), "runtime storage dispatch must be CPU");
  TORCH_CHECK(pool_id >= 0, "pool ID must be nonnegative");
  TORCH_CHECK(target_address > 0, "runtime address must be positive");
  TORCH_CHECK(object_id >= 0, "object ID must be nonnegative");
  TORCH_CHECK(size_bytes > 0, "spill storage size must be positive");
  TORCH_CHECK(data_offset >= 0 && data_offset < size_bytes,
              "spill data offset lies outside the lease");
  const LocalMotionStatus status =
      localmotion_pytorch_validate_object_binding(
          static_cast<uint32_t>(pool_id),
          static_cast<uint64_t>(object_id),
          static_cast<uint64_t>(target_address),
          static_cast<uint64_t>(size_bytes));
  TORCH_CHECK(
      status == LOCALMOTION_STATUS_OK,
      "CPU runtime storage does not name a current pool lease: ",
      localmotion_status_string(status));
  // A mapped lease may start with padding. Rebase storage at the payload so
  // typed views have element-aligned storage offsets as well as addresses.
  auto* base = reinterpret_cast<uint8_t*>(static_cast<uintptr_t>(target_address));
  return at::from_blob(
      base + data_offset,
      {size_bytes - data_offset},
      [](void*) {},
      at::TensorOptions().dtype(at::kByte).device(at::kCPU));
}

}  // namespace

TORCH_LIBRARY_FRAGMENT(localmotion, library) {
  library.def(
      "_make_runtime_cpu_storage(Tensor dispatch, int pool_id, int address, "
      "int object_id, int size, int data_offset=0) -> Tensor");
}

TORCH_LIBRARY_IMPL(localmotion, CPU, library) {
  library.impl("_make_runtime_cpu_storage", TORCH_FN(make_runtime_cpu_storage));
}
