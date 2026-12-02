#pragma once

// torch
#include <ATen/TensorIterator.h>
#include <ATen/native/DispatchStub.h>

namespace at::native {

//! \brief Add an opacity's optical properties into the band's.
/*!
 * The iterator runs over (nwave, ncol, nlyr) with the band's extinction
 * slice as output and the opacity's as input; each element's row along the
 * contiguous property axis is read and updated in the kernel. \p nprop is
 * the opacity's property count.
 */
using accumulate_opacity_fn = void (*)(at::TensorIterator& iter, int nprop);

//! \brief Average the band's summed properties and form the optical depth.
/*!
 * The iterator runs over (nwave, ncol, nlyr) with the band's extinction
 * slice as output and the layer thickness as input. \p nprop is the band's
 * property count and \p albedo_cap the largest single-scattering albedo the
 * solver is given.
 */
using finish_band_fn = void (*)(at::TensorIterator& iter, int nprop,
                                double albedo_cap);

//! \brief Add a scattering opacity, its extinction into the band's dense
//! extinction array.
/*!
 * The iterator runs over (nwave, ncol, nlyr) with the dense extinction array
 * and the band's extinction slice as outputs and the opacity's extinction
 * slice as input. Only the scattering terms of the band's row are updated.
 * \p nprop is the opacity's property count, more than one.
 */
using accumulate_scattering_fn = void (*)(at::TensorIterator& iter, int nprop);

//! \brief call_finish_band with the summed extinction in its own array.
/*!
 * The iterator runs over (nwave, ncol, nlyr) with the band's extinction
 * slice as output and the dense extinction array and the layer thickness as
 * inputs.
 */
using finish_band_extinction_fn = void (*)(at::TensorIterator& iter, int nprop,
                                           double albedo_cap);

DECLARE_DISPATCH(accumulate_opacity_fn, call_accumulate_opacity);
DECLARE_DISPATCH(finish_band_fn, call_finish_band);
DECLARE_DISPATCH(accumulate_scattering_fn, call_accumulate_scattering);
DECLARE_DISPATCH(finish_band_extinction_fn, call_finish_band_extinction);

}  // namespace at::native
