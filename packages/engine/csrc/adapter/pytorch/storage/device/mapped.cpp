// CUDA tensor views over caller-owned pinned host storage.
#include <ATen/ATen.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAException.h>
#include <cuda_runtime_api.h>
#include <torch/library.h>

namespace {

struct MappedOwner {
  at::Tensor host;
  c10::Device device;
  bool representative;
};

at::Tensor pinned_cuda_bytes(const at::Tensor& host, const at::Tensor& dispatch,
                             bool representative) {
  TORCH_CHECK(host.device().is_cpu() && host.is_contiguous() &&
              host.scalar_type() == at::kByte && dispatch.is_cuda(),
              "mapped storage needs contiguous host bytes and a CUDA device");
  c10::cuda::CUDAGuard guard(dispatch.device());
  void* pointer = host.data_ptr();
  C10_CUDA_CHECK(cudaHostGetDevicePointer(&pointer, host.data_ptr(), 0));
  // Both storage views share ownership of the same physical pages. The worker
  // holds this view until all tasks that access it have drained.
  auto* owner = new MappedOwner{host, dispatch.device(), representative};
  c10::DataPtr data(pointer, owner,
                    [](void* context) {
                      auto* owner = static_cast<MappedOwner*>(context);
                      // Build and Measure release synthetic inputs independently
                      // of worker admission. Kernels on other streams may still
                      // be reading the pages. Persistent workers drain at close.
                      if (owner->representative) {
                        c10::cuda::CUDAGuard guard(owner->device);
                        C10_CUDA_CHECK_WARN(cudaDeviceSynchronize());
                      }
                      delete owner;
                    },
                    dispatch.device());
  c10::Storage storage(c10::Storage::use_byte_size_t(), host.numel(),
                       std::move(data), nullptr, false);
  return at::empty({0}, dispatch.options().dtype(at::kByte))
      .set_(storage, 0, {host.numel()}, {1});
}

}  // namespace

TORCH_LIBRARY_FRAGMENT(localmotion, library) {
  library.def("_pinned_cuda_bytes(Tensor host, Tensor dispatch, bool representative=False) -> Tensor");
}
TORCH_LIBRARY_IMPL(localmotion, CUDA, library) {
  library.impl("_pinned_cuda_bytes", TORCH_FN(pinned_cuda_bytes));
}
