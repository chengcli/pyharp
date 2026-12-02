#pragma once

// C/C++
#include <cmath>
#include <cstdint>
#include <type_traits>

// base
#include <configure.h>

// disort
#include <disort/index.h>

// harp
#include <harp/math/complex.h>

#include "cloud_kernels_impl.h"

namespace harp {

template <typename T>
struct MieEfficiencyDevice {
  T qext;
  T qsca;
  T g;
  int status;
};

template <typename T>
struct WaterLiquidMieProperties {
  T extinction;
  T single_scattering_albedo;
  T g;
};

template <typename T>
DISPATCH_MACRO T clamp_value(T value, T lo, T hi) {
  return value < lo ? lo : (value > hi ? hi : value);
}

template <typename T>
DISPATCH_MACRO Complex<T> lentz_log_derivative_device(Complex<T> z, int n,
                                                      int* status) {
  // Continued-fraction coefficients:
  // a_j = (-1)^(j+1) * (2*n + 2*j - 1) / z
  auto const a1 = static_cast<T>(2 * n + 1) / z;
  auto const a2 = -static_cast<T>(2 * n + 3) / z;
  // U_2 = P_2 / P_1
  // V_2 = Q_2 / Q_1
  // These are the numerator and denominator ratios in Lentz's
  // continued-fraction recurrence.
  auto u = a2 + static_cast<T>(1) / a1;
  auto v = a2;
  // delta_2 = F_2 / F_1
  // This ratio measures the change between successive convergents.
  auto ratio = u / v;
  // F_2 = F_1 * delta_2
  // Later iterations accumulate the same product until it converges.
  auto runratio = a1 * ratio;
  T const tolerance = sizeof(T) == sizeof(float) ? static_cast<T>(1.0e-6)
                                                 : static_cast<T>(1.0e-12);
  int iterations = 0;
  int j = 3;
  while (complex_abs(ratio - static_cast<T>(1)) > tolerance) {
    if (++iterations >= 100000) {
      *status = 1;
      break;
    }
    T const sign = (j % 2 == 1) ? static_cast<T>(1) : static_cast<T>(-1);
    auto const aj = sign * static_cast<T>(2 * n + 2 * j - 1) / z;
    u = aj + static_cast<T>(1) / u;
    v = aj + static_cast<T>(1) / v;
    ratio = u / v;
    runratio = runratio * ratio;
    ++j;
  }
  return -static_cast<T>(n) / z + runratio;
}

template <typename T>
DISPATCH_MACRO int mie_nstop(T x) {
  // Wiscombe (1980) criterion for 8 < x < 4200.
  // It specifies where the otherwise infinite Lorenz-Mie series is truncated.
  return static_cast<int>(
      x + static_cast<T>(4.05) * pow(x, static_cast<T>(1.0 / 3.0)) +
      static_cast<T>(2.0));
}

// Small-particle limit, |m| x <= 0.1 (Wiscombe 1979, NCAR/TN-140+STR; MIEV0
// SMALL2, also used by miepython): a1, b1 and a2 expanded in x with the
// O(x^4) relative corrections, so Q_ext = 6 x Re(a1^ + b1^ + 5/3 a2^) needs no
// cancellation. The full series below loses Re(a1) ~ x^6 of a weak absorber to
// round-off in O(x) terms near x = 1e-3, which inflated Q_ext many times.
template <typename T>
DISPATCH_MACRO MieEfficiencyDevice<T> mie_small_particle_device(Complex<T> m,
                                                                T x) {
  MieEfficiencyDevice<T> out{0, 0, 0, 0};
  Complex<T> const I(0, 1);
  auto const m2 = m * m;
  auto const m4 = m2 * m2;
  T const x2 = x * x;
  T const x3 = x2 * x;
  T const x4 = x2 * x2;
  auto denom = m2 + static_cast<T>(2) +
               (static_cast<T>(1) - static_cast<T>(0.7) * m2) * x2 -
               (static_cast<T>(8) * m4 - static_cast<T>(385) * m2 +
                static_cast<T>(350)) *
                   x4 / static_cast<T>(1400) +
               static_cast<T>(2) * I * (m2 - static_cast<T>(1)) * x3 *
                   (static_cast<T>(1) - static_cast<T>(0.1) * x2) /
                   static_cast<T>(3);
  auto const ahat1 = static_cast<T>(2) * I * (m2 - static_cast<T>(1)) /
                     static_cast<T>(3) *
                     (static_cast<T>(1) - static_cast<T>(0.1) * x2 +
                      (static_cast<T>(4) * m2 + static_cast<T>(5)) * x4 /
                          static_cast<T>(1400)) /
                     denom;
  auto const bhat1 =
      I * x2 * (m2 - static_cast<T>(1)) / static_cast<T>(45) *
      (static_cast<T>(1) +
       (static_cast<T>(2) * m2 - static_cast<T>(5)) / static_cast<T>(70) * x2) /
      (static_cast<T>(1) -
       (static_cast<T>(2) * m2 - static_cast<T>(5)) / static_cast<T>(30) * x2);
  auto const ahat2 =
      I * x2 * (m2 - static_cast<T>(1)) / static_cast<T>(15) *
      (static_cast<T>(1) - x2 / static_cast<T>(14)) /
      (static_cast<T>(2) * m2 + static_cast<T>(3) -
       (static_cast<T>(2) * m2 - static_cast<T>(7)) / static_cast<T>(14) * x2);
  T const tsum = complex_norm(ahat1) + complex_norm(bhat1) +
                 static_cast<T>(5.0 / 3.0) * complex_norm(ahat2);
  out.qsca = static_cast<T>(6) * x4 * tsum;
  if (m.i == static_cast<T>(0)) {
    out.qext = out.qsca;
  } else {
    out.qext = static_cast<T>(6) * x *
               (ahat1 + bhat1 + static_cast<T>(5.0 / 3.0) * ahat2).r;
    if (out.qext < out.qsca) out.qext = out.qsca;
  }
  out.g = tsum > static_cast<T>(0)
              ? (ahat1 * complex_conj(ahat2 + bhat1)).r / tsum
              : static_cast<T>(0);
  return out;
}

// Full homogeneous-sphere Lorenz-Mie efficiencies. The recurrence follows
// Bohren and Huffman (1983) and the numerical layout used by miepython:
// m uses the absorbing n-i*k convention and x is the external size parameter.
template <typename T>
DISPATCH_MACRO MieEfficiencyDevice<T> mie_efficiency_device(T nreal, T kimag,
                                                            T x,
                                                            Complex<T>* work,
                                                            int max_order) {
  MieEfficiencyDevice<T> out{0, 0, 0, 0};
  if (!(x > static_cast<T>(0)) || !(nreal > static_cast<T>(0)) ||
      kimag < static_cast<T>(0)) {
    out.status = 2;
    return out;
  }

  Complex<T> const m(nreal, -kimag);
  // Small particles: the expansion, which has no cancellation (above). Single
  // precision evaluates it in double and casts the result.
  if (complex_abs(m) * x <= static_cast<T>(0.1)) {
    if constexpr (std::is_same<T, float>::value) {
      auto const p = mie_small_particle_device(
          Complex<double>(static_cast<double>(nreal),
                          -static_cast<double>(kimag)),
          static_cast<double>(x));
      out.qext = static_cast<T>(p.qext);
      out.qsca = static_cast<T>(p.qsca);
      out.g = static_cast<T>(p.g);
      return out;
    } else {
      return mie_small_particle_device(m, x);
    }
  }

  // The float recurrence loses the small Riccati-Bessel residuals. Up to
  // x=0.5, evaluate the short recurrence in double precision and cast only
  // the public result back to float.
  if constexpr (std::is_same<T, float>::value) {
    if (x <= static_cast<T>(0.5)) {
      int const computed_nstop = mie_nstop(x);
      int const nstop = computed_nstop > 1 ? computed_nstop : 1;
      if (nstop + 2 > max_order) {
        out.status = 3;
        return out;
      }
      constexpr int precise_max_order = 8;
      Complex<double> precise_work[3 * precise_max_order];
      double const precise_x = static_cast<double>(x);
      auto precise = mie_efficiency_device(
          static_cast<double>(nreal), static_cast<double>(kimag), precise_x,
          precise_work, precise_max_order);
      out.qext = static_cast<T>(precise.qext);
      out.qsca = static_cast<T>(precise.qsca);
      out.g = static_cast<T>(precise.g);
      out.status = precise.status;
      return out;
    }
  }

  // The highest retained multipole order grows with the size parameter x.
  int const computed_nstop = mie_nstop(x);
  int const nstop = computed_nstop > 1 ? computed_nstop : 1;
  int const derivative_order = nstop + 1;
  if (derivative_order + 1 > max_order) {
    out.status = 3;
    return out;
  }

  // Divide the caller-provided scratch space into the logarithmic derivatives
  // D_n and the two complex Mie-coefficient sequences a_n and b_n.
  auto* d = work;
  auto* a = d + max_order;
  auto* b = a + max_order;
  auto const z = m * x;
  T const kappa = kimag;
  // D_n(z) = psi'_n(z)/psi_n(z). Wiscombe's criterion chooses the stable
  // recurrence direction; the downward start uses Lentz's continued
  // fraction, matching miepython's validated implementation.
  bool const use_downward =
      nreal < static_cast<T>(1) || nreal > static_cast<T>(10) ||
      kappa > static_cast<T>(10) ||
      x * kappa >= static_cast<T>(3.9) - static_cast<T>(10.8) * nreal +
                       static_cast<T>(13.78) * nreal * nreal;

  if (use_downward) {
    auto last = lentz_log_derivative_device(z, derivative_order, &out.status);
    for (int n = derivative_order; n > 0; --n) {
      auto const nz = static_cast<T>(n) / z;
      last = nz - static_cast<T>(1) / (last + nz);
      d[n - 1] = last;
    }
  } else {
    auto const exponential = complex_exp(Complex<T>(0, -2) * z);
    d[1] = -static_cast<T>(1) / z +
           (static_cast<T>(1) - exponential) /
               ((static_cast<T>(1) - exponential) / z -
                Complex<T>(0, 1) * (static_cast<T>(1) + exponential));
    for (int n = 2; n <= derivative_order; ++n) {
      auto const nz = static_cast<T>(n) / z;
      d[n] = static_cast<T>(1) / (nz - d[n - 1]) - nz;
    }
  }
  if (out.status != 0) return out;

  T const sin_x = sin(x);
  T const cos_x = cos(x);
  T psi_nm1 = sin_x;  // n-1 (n minus 1) Riccati-Bessel function
  T psi_n = psi_nm1 / x - cos_x;
  // xi_n = psi_n + i*chi_n is the outgoing Riccati-Hankel function in the
  // sign convention used by this implementation.
  Complex<T> xi_nm1(psi_nm1, cos_x);  // psi_nm1 + i*chi_nm1
  Complex<T> xi_n(psi_n, cos_x / x + sin_x);

  for (int n = 1; n <= nstop; ++n) {
    auto const dn = d[n];
    auto const nx = static_cast<T>(n) / x;
    auto const da = dn / m + nx;
    auto const db = m * dn + nx;
    // a_n is the electric-type coefficient and b_n is the magnetic-type
    // coefficient in the Lorenz-Mie expansion.
    a[n - 1] = (da * psi_n - psi_nm1) /
               (da * xi_n - xi_nm1);  // Mie-scattering coefficient a_n
    b[n - 1] = (db * psi_n - psi_nm1) /
               (db * xi_n - xi_nm1);  // Mie-scattering coefficient b_n

    // Three-term Riccati-Bessel recurrence advances both function pairs from
    // orders n-1,n to n,n+1 without evaluating derivatives explicitly.
    T const psi_np1 = static_cast<T>(2 * n + 1) * psi_n / x - psi_nm1;
    auto const xi_np1 = static_cast<T>(2 * n + 1) * xi_n / x - xi_nm1;
    psi_nm1 = psi_n;
    psi_n = psi_np1;
    xi_nm1 = xi_n;
    xi_n = xi_np1;
  }

  T ext_sum = 0;
  T sca_sum = 0;
  T g_sum = 0;
  for (int n = 1; n <= nstop; ++n) {
    auto const an = a[n - 1];
    auto const bn = b[n - 1];
    T const weight = static_cast<T>(2 * n + 1);
    ext_sum += weight * (an.r + bn.r);  // Wiscombe 1980, eq.1a
    sca_sum +=
        weight * (complex_norm(an) + complex_norm(bn));  // Wiscombe 1980, eq.1b
    // The asymmetry-factor sum contains a_n*b_n^* and adjacent-order terms;
    // complex_conj() supplies the complex conjugate denoted by the star.
    g_sum += weight / static_cast<T>(n * (n + 1)) *
             (an * complex_conj(bn)).r;  // complex conjugate
    if (n < nstop) {
      auto const an1 = a[n];
      auto const bn1 = b[n];
      g_sum += static_cast<T>(n * (n + 2)) / static_cast<T>(n + 1) *
               (an * complex_conj(an1) + bn * complex_conj(bn1))
                   .r;  // Wiscombe 1980, eq.1c
    }
  }

  T const factor = static_cast<T>(2) / (x * x);
  out.qext = factor * ext_sum;
  out.qsca = factor * sca_sum;
  // Roundoff can make a nonabsorbing calculation very slightly violate
  // qext >= qsca. Enforce nonnegative absorption before forming the albedo.
  if (out.qext < out.qsca) out.qext = out.qsca;
  out.g = out.qsca > static_cast<T>(0)
              ? clamp_value(static_cast<T>(4) * g_sum / (x * x * out.qsca),
                            static_cast<T>(-0.999999), static_cast<T>(0.999999))
              : static_cast<T>(0);
  return out;
}

template <typename T>
DISPATCH_MACRO T mie_size_parameter(T radius_um, T wavelength) {
  T const pi = static_cast<T>(3.141592653589793238462643383279502884);
  return static_cast<T>(2) * pi * radius_um / wavelength;
}

// Optical properties of one cell from the Mie efficiencies of its droplet
// radius at this wavelength. The efficiencies do not depend on the cell, so
// they can be computed once per (wavelength, radius) and shared.
template <typename T>
DISPATCH_MACRO WaterLiquidMieProperties<T> water_liquid_mie_properties_from(
    T molar_conc, T radius_um, T density, T molecular_weight,
    MieEfficiencyDevice<T> const& mie) {
  if (molar_conc == static_cast<T>(0)) return {0, 0, 0};
  if (mie.status != 0) {
    T const nan = static_cast<T>(NAN);
    return {nan, nan, nan};
  }

  T const radius_m = radius_um * static_cast<T>(1.0e-6);
  // kext = Qext*pi*r^2 / (4/3*rho_w*r^3) m^2/kg
  // More explicitly, the particle-mass denominator contains pi:
  // (4/3)*pi*rho_w*r^3. Cancelling pi and one power of r gives
  // 3*Qext/(4*rho_w*r).
  T const mass_extinction =
      static_cast<T>(3) * mie.qext / (static_cast<T>(4) * density * radius_m);
  T const extinction =  // m^-1
      molar_conc * molecular_weight * mass_extinction;
  T const single_scattering_albedo =
      mie.qext > static_cast<T>(0)
          ? clamp_value(mie.qsca / mie.qext, static_cast<T>(0),
                        static_cast<T>(1))
          : static_cast<T>(0);
  return {extinction, single_scattering_albedo, mie.g};
}

//! Layout of one (wavelength, radius) entry of the Mie efficiency table.
namespace mie_entry {
constexpr int kQext = 0;
constexpr int kQsca = 1;
constexpr int kAsym = 2;
constexpr int kStatus = 3;  // nonzero where the series did not converge
constexpr int kWidth = 4;
}  // namespace mie_entry

//! Liquid-water optical properties of one cell at one wavelength.
/*!
 * \param out the cell's row (extinction, albedo, nmom phase moments)
 * \param entry Mie efficiencies of the cell's radius at this wavelength, see
 *        namespace mie_entry
 * \return true when a property is not finite or the extinction is negative
 */
template <typename T>
DISPATCH_MACRO bool water_liquid_mie_row(T* out, T const* entry, T molar_conc,
                                         T radius_um, T density,
                                         T molecular_weight, int nmom) {
  MieEfficiencyDevice<T> const efficiency{
      entry[mie_entry::kQext], entry[mie_entry::kQsca], entry[mie_entry::kAsym],
      static_cast<int>(entry[mie_entry::kStatus])};
  auto const properties = water_liquid_mie_properties_from(
      molar_conc, radius_um, density, molecular_weight, efficiency);
  out[disort::IEX] = properties.extinction;
  out[disort::ISS] = properties.single_scattering_albedo;
  // The Mie series supplies the asymmetry factor g. Until the full Mie phase
  // function is projected directly, use HG moments beta_l = g^l; beta_0 = 1
  // is implicit, so the stored sequence begins with beta_1 = g.
  henyey_greenstein_row(out + disort::IPM, properties.g, nmom);

  auto finite = [](T x) {
    return x == x && x != T(INFINITY) && x != T(-INFINITY);
  };
  bool valid = finite(out[disort::IEX]) && out[disort::IEX] >= T(0) &&
               finite(out[disort::ISS]);
  for (int k = 0; k < nmom; ++k) {
    valid = valid && finite(out[disort::IPM + k]);
  }
  return !valid;
}

template <typename T>
DISPATCH_MACRO WaterLiquidMieProperties<T> water_liquid_mie_properties(
    T molar_conc, T wavelength, T radius_um, T density, T ref_real, T ref_imag,
    T molecular_weight, Complex<T>* work, int max_order) {
  if (molar_conc == static_cast<T>(0)) return {0, 0, 0};
  auto const mie = mie_efficiency_device(
      ref_real, ref_imag, mie_size_parameter(radius_um, wavelength), work,
      max_order);
  return water_liquid_mie_properties_from(molar_conc, radius_um, density,
                                          molecular_weight, mie);
}

}  // namespace harp
