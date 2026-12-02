#pragma once

// torch
#include <torch/torch.h>

namespace harp {

//! Add one opacity's optical properties into the band's.
/*!
 * \param prop band properties (nwave, ncol, nlyr, nprop), updated in place:
 *        extinction, extinction-weighted albedo, and albedo- and
 *        extinction-weighted phase moments
 * \param kdata the opacity's (nwave, ncol, nlyr, nprop_k), nprop_k <= nprop
 */
void accumulate_opacity(torch::Tensor& prop, torch::Tensor const& kdata);

//! Turn the band's summed properties into solver input, in place.
/*!
 * Averages the phase moments and the albedo, multiplies the extinction by
 * the layer thickness, and clamps the albedo to at most \p albedo_cap.
 * \param dz layer thickness, (nlyr,) or (ncol, nlyr)
 */
void finish_band_properties(torch::Tensor& prop, torch::Tensor const& dz,
                            double albedo_cap);

//! Add one opacity's optical properties, its extinction into a dense array.
/*!
 * The band's extinction is summed in \p extinction, one value per cell,
 * instead of in the first entry of every property row. An absorbing opacity
 * (one property) then passes over that array alone; a scattering one also
 * adds its albedo and moment terms to \p prop, whose extinction entries are
 * left as they are. The sums are those of the two-argument overload, in the
 * same order.
 * \param extinction band extinction (nwave, ncol, nlyr), updated in place
 * \param prop band properties (nwave, ncol, nlyr, nprop), updated in place
 * \param kdata the opacity's (nwave, ncol, nlyr, nprop_k), nprop_k <= nprop
 */
void accumulate_opacity(torch::Tensor& extinction, torch::Tensor& prop,
                        torch::Tensor const& kdata);

//! Turn the properties summed with a dense extinction array into solver
//! input.
/*!
 * As the three-argument overload, with the summed extinction read from
 * \p extinction; the extinction entries of \p prop receive the optical
 * thickness.
 */
void finish_band_properties(torch::Tensor& prop,
                            torch::Tensor const& extinction,
                            torch::Tensor const& dz, double albedo_cap);

}  // namespace harp
