// C/C++
#include <cmath>

// external
#include <gtest/gtest.h>

// harp
#include <harp/radiation/bbflux.hpp>

#include "device_testing.hpp"

// The checks below are independent of the units and normalisation of the
// flux: they test the Planck spectral shape, the T^4 law of the full band and
// the additivity of band integrals.
//
// The shape is checked twice: exactly (1e-9) with the second radiation constant
// each function uses (the exact SI value h c / k for both wavenumbers and
// wavelengths), and within 1% with the CODATA value.
static double const c2_codata = 1.438776877;  // [cm K]
static double const c2_wavenumber =
    1.438776877503933;  // bbflux_wavenumber(wave, ...)
static double const c2_wavelength =
    6.62607015e-34 * 299792458.0 / 1.380649e-23 * 100.0;  // bbflux_wavelength

// Planck shape in wavenumber: F(nu) ~ nu^3 / (exp(c2 nu / T) - 1)
static double planck_nu_shape(double nu, double T, double c2) {
  return nu * nu * nu / std::expm1(c2 * nu / T);
}

// Planck shape in wavelength [um]: F(lambda) ~ lambda^-5 / (exp(c2 / lambda /
// T) - 1)
static double planck_lambda_shape(double lam_um, double T, double c2) {
  double lam_cm = lam_um * 1e-4;
  return std::pow(lam_cm, -5) / std::expm1(c2 / (lam_cm * T));
}

TEST(BBFluxTest, Wavenumber1) {
  torch::Tensor wave =
      torch::tensor({100.0, 500.0, 1000.0, 2000.0}, torch::kFloat64);
  double temp = 300.0;
  int ncol = 2;

  auto result = harp::bbflux_wavenumber(wave, temp, ncol);

  ASSERT_EQ(result.sizes(), (std::vector<int64_t>{4, 2}));
  EXPECT_TRUE(torch::equal(result.select(1, 0), result.select(1, 1)));
  EXPECT_TRUE((result > 0).all().item<bool>());
  for (int i = 1; i < 4; ++i) {
    double nu = wave[i].item<double>(), nu0 = wave[0].item<double>();
    double ratio = result[i][0].item<double>() / result[0][0].item<double>();
    double exact = planck_nu_shape(nu, temp, c2_wavenumber) /
                   planck_nu_shape(nu0, temp, c2_wavenumber);
    double codata = planck_nu_shape(nu, temp, c2_codata) /
                    planck_nu_shape(nu0, temp, c2_codata);
    EXPECT_NEAR(ratio, exact, 1e-9 * exact) << "nu = " << nu;
    EXPECT_NEAR(ratio, codata, 1e-2 * codata) << "nu = " << nu;
  }
}

TEST(BBFluxTest, Wavenumber2) {
  torch::Tensor temp = torch::tensor({100.0, 200.0, 300.0}, torch::kFloat64);

  // over (nearly) the whole spectrum the band integral scales as T^4
  auto full = harp::bbflux_wavenumber(1.0, 1.0e5, temp).flatten();
  ASSERT_EQ(full.numel(), 3);
  for (int i = 1; i < 3; ++i) {
    double ratio = full[i].item<double>() / full[0].item<double>();
    double expected = std::pow(temp[i].item<double>() / 100.0, 4);
    EXPECT_NEAR(ratio, expected, 1e-6 * expected);
  }

  // band integrals add up; the split points keep v = c2 nu / T away from 1.5
  auto lo = harp::bbflux_wavenumber(100.0, 800.0, temp).flatten();
  auto hi = harp::bbflux_wavenumber(800.0, 10000.0, temp).flatten();
  auto both = harp::bbflux_wavenumber(100.0, 10000.0, temp).flatten();
  for (int i = 0; i < 3; ++i) {
    double sum = lo[i].item<double>() + hi[i].item<double>();
    EXPECT_NEAR(sum, both[i].item<double>(), 1e-6 * both[i].item<double>());
    EXPECT_GT(lo[i].item<double>(), 0.0);
    EXPECT_GT(hi[i].item<double>(), 0.0);
  }
}

TEST(BBFluxTest, Wavelength) {
  torch::Tensor wave = torch::tensor({5.0, 10.0, 20.0, 50.0}, torch::kFloat64);
  double temp = 300.0;
  int ncol = 2;

  auto result = harp::bbflux_wavelength(wave, temp, ncol);

  ASSERT_EQ(result.sizes(), (std::vector<int64_t>{4, 2}));
  EXPECT_TRUE(torch::equal(result.select(1, 0), result.select(1, 1)));
  EXPECT_TRUE((result > 0).all().item<bool>());
  for (int i = 1; i < 4; ++i) {
    double lam = wave[i].item<double>(), lam0 = wave[0].item<double>();
    double ratio = result[i][0].item<double>() / result[0][0].item<double>();
    double exact = planck_lambda_shape(lam, temp, c2_wavelength) /
                   planck_lambda_shape(lam0, temp, c2_wavelength);
    double codata = planck_lambda_shape(lam, temp, c2_codata) /
                    planck_lambda_shape(lam0, temp, c2_codata);
    EXPECT_NEAR(ratio, exact, 1e-9 * exact) << "lambda = " << lam;
    EXPECT_NEAR(ratio, codata, 1e-2 * codata) << "lambda = " << lam;
  }
}

namespace {

// The band integral through the tensor expressions: a temperature that is
// being differentiated keeps the fused kernel out.
torch::Tensor tensor_path(torch::Tensor const& wn1, torch::Tensor const& wn2,
                          torch::Tensor const& temp) {
  auto tracked = temp.detach().clone().set_requires_grad(true);
  return harp::bbflux_wavenumber(wn1, wn2, tracked).detach();
}

// Largest |a - b| over the largest |b| of the same spectral column: the band
// values of one temperature span hundreds of orders of magnitude, and what a
// flux sees is the error against the bands that carry the emission.
double worst_error(torch::Tensor const& a, torch::Tensor const& b) {
  auto scale = b.abs().amax(0, /*keepdim=*/true);
  return ((a - b).abs() / scale).max().item<double>();
}

// The two paths run the same operations in the same order, but the tensor
// path takes exp and pow from torch's vectorized math and the kernel from
// libm (or the device), which may differ in the last bit. A band is the
// difference of two cumulative fractions, so that bit is amplified by the
// ratio of the fraction to the band: a few hundred for 20 cm^-1 bins at
// 3000 K, a few thousand for 1 cm^-1 bins. Neither path is the more accurate.
double band_tolerance(torch::Dtype dtype) {
  return dtype == torch::kFloat64 ? 5e-12 : 1e-3;
}

// Planck radiance per wavenumber integrated by Simpson's rule
double planck_quadrature(double wn1, double wn2, double temp) {
  double const c1 = 1.1910429723971884e-8;
  auto radiance = [&](double nu) {
    return nu == 0.0
               ? 0.0
               : c1 * nu * nu * nu / std::expm1(c2_wavenumber * nu / temp);
  };
  int const n = 2000;
  double const h = (wn2 - wn1) / n;
  double sum = radiance(wn1) + radiance(wn2);
  for (int i = 1; i < n; ++i) {
    sum += (i % 2 ? 4.0 : 2.0) * radiance(wn1 + i * h);
  }
  return sum * h / 3.0;
}

}  // namespace

TEST_P(DeviceTest, FusedBandMatchesTensorPath) {
  auto opt = torch::TensorOptions().dtype(dtype).device(device);
  double const tol = band_tolerance(dtype);

  // 20 cm^-1 bins from 10 to 8010 cm^-1 against 40 to 3000 K, in the
  // (nwave, 1, 1) by (ncol, nlev) layout the Toon solver asks for: every
  // branch of the two series, on both sides of v = c2 nu / T = 1.5.
  auto edges = torch::linspace(10.0, 8010.0, 401, opt);
  auto wn1 = edges.narrow(0, 0, 400).view({-1, 1, 1});
  auto wn2 = edges.narrow(0, 1, 400).view({-1, 1, 1});
  auto temp =
      torch::logspace(std::log10(40.0), std::log10(3000.0), 60, 10.0, opt)
          .view({3, 20});

  auto fused = harp::bbflux_wavenumber(wn1, wn2, temp);
  auto reference = tensor_path(wn1, wn2, temp);
  ASSERT_EQ(fused.sizes(), reference.sizes());
  ASSERT_EQ(fused.scalar_type(), reference.scalar_type());
  ASSERT_FALSE(fused.requires_grad());
  EXPECT_TRUE(torch::isfinite(fused).all().item<bool>());
  EXPECT_LT(worst_error(fused, reference), tol);

  // 1 cm^-1 bins, where the two edges of a bin nearly cancel
  auto fine = torch::linspace(100.0, 1100.0, 1001, opt);
  auto f1 = fine.narrow(0, 0, 1000).view({-1, 1});
  auto f2 = fine.narrow(0, 1, 1000).view({-1, 1});
  auto tfine = torch::tensor({90.0, 250.0, 700.0, 1900.0}, opt);
  EXPECT_LT(worst_error(harp::bbflux_wavenumber(f1, f2, tfine),
                        tensor_path(f1, f2, tfine)),
            20 * tol);
}

TEST_P(DeviceTest, FusedBandCoversTheSeriesSwitch) {
  // Edges on, just below and just above v = 1.5, and a band across it: each
  // edge is in exactly one series.
  auto opt = torch::TensorOptions().dtype(dtype).device(device);
  double const tol = band_tolerance(dtype);
  double const c2 = c2_wavenumber;
  double const T = 300.0;
  double const at = 1.5 * T / c2;
  auto wn1 =
      torch::tensor({0.0, 0.5 * at, at, at, 0.999 * at, 1.001 * at}, opt);
  auto wn2 =
      torch::tensor({at, at, 2.0 * at, 40.0 * at, 1.001 * at, 600.0 * at}, opt);
  auto temp = torch::full({1}, T, opt);

  auto fused = harp::bbflux_wavenumber(wn1, wn2, temp);
  auto reference = tensor_path(wn1, wn2, temp);
  EXPECT_LT(worst_error(fused.unsqueeze(-1), reference.unsqueeze(-1)), tol);
  EXPECT_TRUE((fused > 0).all().item<bool>());
}

TEST_P(DeviceTest, FusedScalarBandMatchesTensorPath) {
  auto opt = torch::TensorOptions().dtype(dtype).device(device);
  double const tol = band_tolerance(dtype);
  auto temp = torch::linspace(60.0, 2500.0, 37, opt).view({37, 1});

  for (auto [lo, hi] : {std::pair<double, double>{20.0, 40.0},
                        {300.0, 600.0},
                        {1.0, 1.0e5},
                        {7980.0, 8000.0}}) {
    auto fused = harp::bbflux_wavenumber(lo, hi, temp);
    auto tracked = temp.detach().clone().set_requires_grad(true);
    auto reference = harp::bbflux_wavenumber(lo, hi, tracked).detach();
    ASSERT_EQ(fused.sizes(), reference.sizes());
    // against the warmest temperature: a cold one emits nothing a float32
    // can hold in the last band
    EXPECT_LT(worst_error(fused, reference), tol)
        << lo << " - " << hi << " cm^-1";
  }
}

TEST_P(DeviceTest, FusedBandKeepsEqualEdgesAsRadiance) {
  // An element with equal edges is the radiance per wavenumber there, the
  // others the band integral, as on the tensor path.
  auto opt = torch::TensorOptions().dtype(dtype).device(device);
  double const tol = band_tolerance(dtype);
  auto wn1 = torch::tensor({500.0, 500.0, 900.0}, opt).view({-1, 1});
  auto wn2 = torch::tensor({500.0, 520.0, 900.0}, opt).view({-1, 1});
  auto temp = torch::tensor({150.0, 300.0, 1200.0}, opt);

  auto fused = harp::bbflux_wavenumber(wn1, wn2, temp);
  auto reference = tensor_path(wn1, wn2, temp);
  EXPECT_LT(((fused - reference).abs() / reference).max().item<double>(), tol);
}

TEST_P(DeviceTest, FusedBandEqualsThePlanckIntegral) {
  // Independent of the tensor path: the kernel against a quadrature of the
  // Planck function, on bands below, across and above v = 1.5.
  if (dtype != torch::kFloat64) {
    GTEST_SKIP() << "the quadrature is compared in double precision";
  }
  auto opt = torch::TensorOptions().dtype(dtype).device(device);
  std::vector<double> lower = {0.0, 20.0, 300.0, 300.0, 1000.0, 2500.0};
  std::vector<double> upper = {50.0, 40.0, 320.0, 900.0, 1050.0, 2520.0};
  std::vector<double> temps = {150.0, 300.0, 1000.0, 2500.0};

  auto band = harp::bbflux_wavenumber(torch::tensor(lower, opt).view({-1, 1}),
                                      torch::tensor(upper, opt).view({-1, 1}),
                                      torch::tensor(temps, opt))
                  .cpu();
  for (size_t i = 0; i < lower.size(); ++i) {
    for (size_t j = 0; j < temps.size(); ++j) {
      double const expected = planck_quadrature(lower[i], upper[i], temps[j]);
      double const total = 5.670374419184429e-8 / M_PI * std::pow(temps[j], 4);
      // The series are cut at 1e-12 of sigma T^4 / pi.
      EXPECT_NEAR(band[i][j].item<double>(), expected,
                  1e-9 * expected + 1e-11 * total)
          << lower[i] << " - " << upper[i] << " cm^-1 at " << temps[j] << " K";
    }
  }
}

TEST_P(DeviceTest, FusedBandLeavesTrackedTemperatureToTensorPath) {
  // A temperature that is being differentiated must still reach the graph.
  auto opt = torch::TensorOptions().dtype(dtype).device(device);
  auto wn1 = torch::tensor({100.0, 800.0}, opt).view({-1, 1});
  auto wn2 = torch::tensor({800.0, 3000.0}, opt).view({-1, 1});
  auto temp = torch::tensor({250.0, 600.0}, opt).set_requires_grad(true);

  auto band = harp::bbflux_wavenumber(wn1, wn2, temp);
  ASSERT_TRUE(band.requires_grad());
  band.sum().backward();
  ASSERT_TRUE(temp.grad().defined());
  // A warmer blackbody emits more in every band.
  EXPECT_TRUE((temp.grad() > 0).all().item<bool>());
}

int main(int argc, char** argv) {
  ::testing::InitGoogleTest(&argc, argv);
  return RUN_ALL_TESTS();
}
