// torch
#include <ATen/Dispatch.h>
#include <ATen/TensorIterator.h>
#include <ATen/native/DispatchStub.h>
#include <c10/cuda/CUDAGuard.h>

// harp
#include <harp/loops.cuh>

#include "planck_band_dispatch.hpp"
#include "planck_band_impl.h"

namespace harp {

void call_planck_band_cuda(at::TensorIterator& iter, double conc,
                           double scale) {
  at::cuda::CUDAGuard device_guard(iter.device());

  AT_DISPATCH_FLOATING_TYPES(iter.dtype(), "planck_band_cuda", [&] {
    auto const c = static_cast<scalar_t>(conc);
    auto const s = static_cast<scalar_t>(scale);
    native::gpu_kernel<4>(
        iter, [=] GPU_LAMBDA(char* const data[4], unsigned int strides[4]) {
          auto out = reinterpret_cast<scalar_t*>(data[0] + strides[0]);
          auto a1 = *reinterpret_cast<scalar_t const*>(data[1] + strides[1]);
          auto a2 = *reinterpret_cast<scalar_t const*>(data[2] + strides[2]);
          auto temp = *reinterpret_cast<scalar_t const*>(data[3] + strides[3]);
          *out = planck_band_element(a1, a2, temp, c, s);
        });
  });
}

}  // namespace harp

namespace at::native {

REGISTER_CUDA_DISPATCH(call_planck_band, &harp::call_planck_band_cuda);

}  // namespace at::native
