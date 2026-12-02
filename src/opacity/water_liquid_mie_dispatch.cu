// torch
#include <ATen/Dispatch.h>
#include <ATen/TensorIterator.h>
#include <ATen/native/DispatchStub.h>
#include <c10/cuda/CUDAGuard.h>

// harp
#include <harp/loops.cuh>

#include "water_liquid_mie_dispatch.hpp"
#include "water_liquid_mie_impl.h"

namespace harp {

void call_water_liquid_mie_efficiency_cuda(at::TensorIterator& iter,
                                           int max_order) {
  at::cuda::CUDAGuard device_guard(iter.device());

  AT_DISPATCH_FLOATING_TYPES(
      iter.dtype(), "call_water_liquid_mie_efficiency_cuda", [&] {
        using ComplexScalar = Complex<scalar_t>;
        size_t const work_size = 3 * static_cast<size_t>(max_order) *
                                 sizeof(ComplexScalar);
        native::gpu_chunk_kernel<8>(
            iter, work_size,
            [=] GPU_LAMBDA(char* const data[8], unsigned int strides[8],
                           char* work) {
              auto qext = reinterpret_cast<scalar_t*>(data[0] + strides[0]);
              auto qsca = reinterpret_cast<scalar_t*>(data[1] + strides[1]);
              auto g = reinterpret_cast<scalar_t*>(data[2] + strides[2]);
              auto status = reinterpret_cast<scalar_t*>(data[3] + strides[3]);
              auto wave = reinterpret_cast<scalar_t*>(data[4] + strides[4]);
              auto re = reinterpret_cast<scalar_t*>(data[5] + strides[5]);
              auto real = reinterpret_cast<scalar_t*>(data[6] + strides[6]);
              auto imag = reinterpret_cast<scalar_t*>(data[7] + strides[7]);
              auto* work_ptr = reinterpret_cast<ComplexScalar*>(work);
              auto const mie = mie_efficiency_device(
                  *real, *imag, mie_size_parameter(*re, *wave), work_ptr,
                  max_order);
              *qext = mie.qext;
              *qsca = mie.qsca;
              *g = mie.g;
              *status = static_cast<scalar_t>(mie.status);
            });
      });
}

void call_water_liquid_mie_fill_cuda(at::TensorIterator& iter,
                                      at::Tensor const& table, int64_t nre,
                                      int nmom, double molecular_weight) {
  at::cuda::CUDAGuard device_guard(iter.device());

  AT_DISPATCH_FLOATING_TYPES(
      iter.dtype(), "call_water_liquid_mie_fill_cuda", [&] {
        auto entries = table.data_ptr<scalar_t>();
        auto const weight = static_cast<scalar_t>(molecular_weight);
        native::gpu_kernel<7>(
            iter, [=] GPU_LAMBDA(char* const data[7], unsigned int strides[7]) {
              auto out = reinterpret_cast<scalar_t*>(data[0] + strides[0]);
              auto invalid = reinterpret_cast<uint8_t*>(data[1] + strides[1]);
              auto wave =
                  *reinterpret_cast<int64_t const*>(data[2] + strides[2]);
              auto radius =
                  *reinterpret_cast<int64_t const*>(data[3] + strides[3]);
              auto conc =
                  *reinterpret_cast<scalar_t const*>(data[4] + strides[4]);
              auto re = *reinterpret_cast<scalar_t const*>(data[5] + strides[5]);
              auto density =
                  *reinterpret_cast<scalar_t const*>(data[6] + strides[6]);
              *invalid = water_liquid_mie_row(
                  out, entries + (wave * nre + radius) * mie_entry::kWidth,
                  conc, re, density, weight, nmom);
            });
      });
}

}  // namespace harp

namespace at::native {

REGISTER_CUDA_DISPATCH(call_water_liquid_mie_efficiency,
                       &harp::call_water_liquid_mie_efficiency_cuda);
REGISTER_CUDA_DISPATCH(call_water_liquid_mie_fill,
                       &harp::call_water_liquid_mie_fill_cuda);

}  // namespace at::native
