#pragma once

// torch
#include <ATen/TensorIterator.h>
#include <ATen/native/DispatchStub.h>

namespace at::native {

//! \brief Integrate the Planck radiance over a band, element by element.
/*!
 * The iterator's operands are the output, c2 times the lower wavenumber,
 * c2 times the upper wavenumber and the temperature, broadcast against each
 * other. \p conc is 15 / pi^4 and \p scale is sigma / pi.
 */
using planck_band_fn = void (*)(at::TensorIterator& iter, double conc,
                                double scale);

DECLARE_DISPATCH(planck_band_fn, call_planck_band);

}  // namespace at::native
