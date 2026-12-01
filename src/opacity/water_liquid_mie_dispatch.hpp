#pragma once

// torch
#include <ATen/TensorIterator.h>
#include <ATen/native/DispatchStub.h>

namespace at::native {

// Mie efficiencies (qext, qsca, g, status) per (wavelength, radius).
using water_liquid_mie_efficiency_fn = void (*)(at::TensorIterator& iter,
                                                int max_order);

//! \brief Liquid-water optical properties on the (wavelength, column, layer)
//! grid, from those efficiencies.
/*!
 * The iterator runs over (nwave, ncol, nlyr): outputs are the result's
 * extinction slice, whose contiguous row holds the 2 + nmom properties, and
 * a uint8 flag set where a property is invalid; inputs are the wavelength
 * index, the cell's index into the distinct radii, the molar concentration,
 * the radius and the water density. \p table holds harp::mie_entry::kWidth
 * values per (wavelength, radius), \p nre radii per wavelength.
 */
using water_liquid_mie_fill_fn = void (*)(at::TensorIterator& iter,
                                          at::Tensor const& table, int64_t nre,
                                          int nmom, double molecular_weight);

DECLARE_DISPATCH(water_liquid_mie_efficiency_fn,
                 call_water_liquid_mie_efficiency);
DECLARE_DISPATCH(water_liquid_mie_fill_fn, call_water_liquid_mie_fill);

}  // namespace at::native
