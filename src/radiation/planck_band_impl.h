#pragma once

// C/C++
// math.h rather than cmath: it puts the float overloads of exp and pow in the
// global namespace, on the host and on the device alike
#include <math.h>

// base
#include <configure.h>

// harp
#include <harp/math/rounding.h>

namespace harp {

// Switch between the two series of the band Planck function, in v = c2 nu / T
constexpr double kPlanckVcut = 1.5;

// Terms kept of the exponential series; the first neglected one is below
// 1e-12 of sigma T^4 / pi at the switch
constexpr int kPlanckNexp = 16;

//! Fraction of sigma T^4 / pi emitted below v, power series (Bernoulli
//! numbers up to B14, first neglected term 6e-12 at v = 1.5).
/*!
 * Mirrors, operation for operation, the tensor expression in bbflux.cpp.
 * \param conc 15 / pi^4, evaluated once by the caller
 */
template <typename T>
DISPATCH_MACRO T planck_fraction_below_element(T v, T conc) {
  T const vsq = rn_mul(v, v);
  T s = rn_add(T(-691.0 / 19615115520000.0),
               rn_mul(vsq, T(1.0 / 1270312243200.0)));
  s = rn_add(T(1.0 / 622702080.0), rn_mul(vsq, s));
  s = rn_add(T(-1.0 / 13305600.0), rn_mul(vsq, s));
  s = rn_add(T(1.0 / 272160.0), rn_mul(vsq, s));
  s = rn_add(T(-1.0 / 5040.0), rn_mul(vsq, s));
  s = rn_add(T(1.0 / 60.0), rn_mul(vsq, s));
  s = rn_add(T(-1.0 / 8.0), rn_mul(v, s));
  s = rn_add(T(1.0 / 3.0), rn_mul(v, s));
  return rn_mul(rn_mul(rn_mul(conc, vsq), v), s);
}

//! Fraction of sigma T^4 / pi emitted above v, exponential series.
/*!
 * The terms are positive and each is less than exp(-v) times the one before
 * (the cubic grows by at most ((m + 1) / m)^3 and the divisor by
 * ((m + 1) / m)^4), so once a term no longer changes the sum none after it
 * does: stopping there returns the same bits as adding all kPlanckNexp. A
 * NaN never compares equal and runs the whole series.
 */
template <typename T>
DISPATCH_MACRO T planck_fraction_above_element(T v, T conc) {
  T const ex = exp(-v);
  T exm = T(1);
  T d = T(0);
  for (int m = 1; m <= kPlanckNexp; ++m) {
    T const mv = rn_mul(T(m), v);
    exm = rn_mul(exm, ex);
    T const m4 = T(static_cast<double>(m) * m * m * m);
    T const cubic =
        rn_add(T(6), rn_mul(mv, rn_add(T(6), rn_mul(mv, rn_add(T(3), mv)))));
    T const next = rn_add(d, rn_div(rn_mul(exm, cubic), m4));
    if (next == d) break;
    d = next;
  }
  return rn_mul(conc, d);
}

//! Planck radiance integrated over one band at one temperature.
/*!
 * Only the series each edge needs is evaluated: the tensor expression
 * evaluates both for every edge and selects afterwards.
 *
 * \param a1 c2 times the lower wavenumber [K]
 * \param a2 c2 times the upper wavenumber [K]
 * \param temp temperature [K]
 * \param conc 15 / pi^4
 * \param scale sigma / pi [W m^-2 K^-4 sr^-1]
 * \return band radiance [W m^-2 sr^-1]
 */
template <typename T>
DISPATCH_MACRO T planck_band_element(T a1, T a2, T temp, T conc, T scale) {
  T const v1 = rn_div(a1, temp);
  T const v2 = rn_div(a2, temp);
  bool const small1 = v1 <= T(kPlanckVcut);
  bool const small2 = v2 <= T(kPlanckVcut);

  T fraction;
  if (small1 && small2) {
    fraction = rn_sub(planck_fraction_below_element(v2, conc),
                      planck_fraction_below_element(v1, conc));
  } else if (small1) {
    fraction = rn_sub(rn_sub(T(1), planck_fraction_below_element(v1, conc)),
                      planck_fraction_above_element(v2, conc));
  } else {
    T const d2 = small2 ? T(0) : planck_fraction_above_element(v2, conc);
    fraction = rn_sub(planck_fraction_above_element(v1, conc), d2);
  }
  return rn_mul(rn_mul(fraction, scale), pow(temp, T(4)));
}

}  // namespace harp
