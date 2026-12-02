// external
#include <gtest/gtest.h>

// C/C++
#include <cmath>

// torch
#include <torch/torch.h>

// harp
#include <harp/opacity/opacity_options.hpp>
#include <harp/opacity/water_liquid_mie.hpp>

#include "device_testing.hpp"

namespace harp {
extern std::vector<double> species_weights;
}  // namespace harp

namespace {

harp::OpacityOptions mie_options(int nmom = 3) {
  auto options = harp::OpacityOptionsImpl::create();
  options->type("water-liquid-mie").species_ids({0}).nmom(nmom);
  return options;
}

}  // namespace

TEST(TestMieWaterLiquid, MatchesMiepythonHomogeneousSphere) {
  harp::species_weights = {18.01528e-3};
  harp::MieWaterLiquid cloud(mie_options());
  auto conc = torch::tensor({{{1.0}}}, torch::kFloat64);
  std::map<std::string, torch::Tensor> atm;
  // radius=1 um and wavelength=pi um give size parameter x=2.
  atm["wavelength"] = torch::tensor({std::acos(-1.0)}, torch::kFloat64);
  atm["re"] = torch::tensor(1.0, torch::kFloat64);
  atm["water_density"] = torch::tensor(1000.0, torch::kFloat64);
  atm["refractive_index_real"] = torch::tensor(1.5, torch::kFloat64);
  atm["refractive_index_imag"] = torch::tensor(0.1, torch::kFloat64);

  auto result = cloud->forward(conc, atm);
  ASSERT_EQ(result.sizes(), torch::IntArrayRef({1, 1, 1, 5}));

  // miepython 3.0.2: efficiencies_mx(1.5-0.1j, 2.0).
  double constexpr qext = 1.9414784337094511;
  double constexpr qsca = 1.2861679736548954;
  double constexpr g = 0.65708302470664659;
  double const expected_extinction =
      18.01528e-3 * 3.0 * qext / (4.0 * 1000.0 * 1.0e-6);
  EXPECT_NEAR(result[0][0][0][0].item<double>(), expected_extinction, 1.e-11);
  EXPECT_NEAR(result[0][0][0][1].item<double>(), qsca / qext, 1.e-13);
  EXPECT_NEAR(result[0][0][0][2].item<double>(), g, 1.e-13);
  EXPECT_NEAR(result[0][0][0][3].item<double>(), g * g, 1.e-13);
  EXPECT_NEAR(result[0][0][0][4].item<double>(), g * g * g, 1.e-13);
}

TEST(TestMieWaterLiquid, MatchesMiepythonAtCloudDropletSize) {
  harp::species_weights = {18.01528e-3};
  harp::MieWaterLiquid cloud(mie_options(2));
  auto conc = torch::tensor({{{1.0}}}, torch::kFloat64);
  std::map<std::string, torch::Tensor> atm;
  // A 10 um droplet at 0.5 um has x=40*pi, representative of visible-cloud
  // scattering and much larger than the small-particle test above.
  atm["wavelength"] = torch::tensor({0.5}, torch::kFloat64);
  atm["re"] = torch::tensor(10.0, torch::kFloat64);
  atm["water_density"] = torch::tensor(1000.0, torch::kFloat64);
  atm["refractive_index_real"] = torch::tensor(1.33, torch::kFloat64);
  atm["refractive_index_imag"] = torch::tensor(0.0, torch::kFloat64);

  auto result = cloud->forward(conc, atm);
  // miepython 3.0.2: efficiencies_mx(1.33+0j, 40*pi).
  double constexpr qext = 2.024790517667344;
  double constexpr g = 0.86534861804349872;
  double const expected_extinction =
      18.01528e-3 * 3.0 * qext / (4.0 * 1000.0 * 10.0e-6);
  EXPECT_NEAR(result[0][0][0][0].item<double>(), expected_extinction, 1.e-11);
  EXPECT_NEAR(result[0][0][0][1].item<double>(), 1.0, 1.e-13);
  EXPECT_NEAR(result[0][0][0][2].item<double>(), g, 1.e-13);
  EXPECT_NEAR(result[0][0][0][3].item<double>(), g * g, 1.e-13);
}

TEST(TestMieWaterLiquid, UsesBuiltInSegelsteinWaterIndices) {
  harp::species_weights = {18.01528e-3};
  harp::MieWaterLiquid cloud(mie_options(2));
  auto conc = torch::tensor({{{0.01}}}, torch::kFloat64);
  std::map<std::string, torch::Tensor> atm;
  atm["wavelength"] = torch::tensor({0.5, 1.0, 10.0, 100.0}, torch::kFloat64);
  atm["re"] = torch::tensor(10.0, torch::kFloat64);
  auto result = cloud->forward(conc, atm);
  EXPECT_TRUE(torch::all(torch::isfinite(result)).item<bool>());
  EXPECT_TRUE(torch::all(result.select(-1, 0) > 0.0).item<bool>());
  EXPECT_TRUE(torch::all(result.select(-1, 1) >= 0.0).item<bool>());
  EXPECT_TRUE(torch::all(result.select(-1, 1) <= 1.0).item<bool>());
}

TEST(TestMieWaterLiquid, BuiltInSegelsteinExactGridPointsMatchOverrides) {
  harp::species_weights = {18.01528e-3};
  harp::MieWaterLiquid cloud(mie_options(1));
  auto conc = torch::tensor({{{0.01}}}, torch::kFloat64);

  std::map<std::string, torch::Tensor> builtin_atm;
  builtin_atm["wavelength"] = torch::tensor({0.1, 1000.0}, torch::kFloat64);
  builtin_atm["re"] = torch::tensor(10.0, torch::kFloat64);
  builtin_atm["water_density"] = torch::tensor(1000.0, torch::kFloat64);

  std::map<std::string, torch::Tensor> override_atm = builtin_atm;
  override_atm["refractive_index_real"] =
      torch::tensor({1.476628, 2.399111}, torch::kFloat64);
  override_atm["refractive_index_imag"] =
      torch::tensor({5.4298789e-1, 1.0418139}, torch::kFloat64);

  auto builtin = cloud->forward(conc, builtin_atm);
  auto expected = cloud->forward(conc, override_atm);
  EXPECT_TRUE(torch::allclose(builtin, expected, 1.0e-12, 1.0e-14));
}

TEST(TestMieWaterLiquid, ScalesLinearlyWithLiquidWaterContent) {
  harp::species_weights = {18.01528e-3};
  harp::MieWaterLiquid cloud(mie_options(1));
  auto conc = torch::tensor({{{1.0}}, {{2.0}}}, torch::kFloat64);
  std::map<std::string, torch::Tensor> atm;
  atm["wavelength"] = torch::tensor({0.55}, torch::kFloat64);
  atm["re"] = torch::tensor(10.0, torch::kFloat64);
  auto result = cloud->forward(conc, atm);
  EXPECT_NEAR(result[0][1][0][0].item<double>(),
              2.0 * result[0][0][0][0].item<double>(), 1.e-12);
  EXPECT_NEAR(result[0][1][0][1].item<double>(),
              result[0][0][0][1].item<double>(), 1.e-14);
}

TEST(TestMieWaterLiquid, RequiresRadiusAndCompleteIndexOverride) {
  harp::species_weights = {18.01528e-3};
  harp::MieWaterLiquid cloud(mie_options(1));
  auto conc = torch::tensor({{{1.0}}}, torch::kFloat64);
  std::map<std::string, torch::Tensor> atm;
  atm["wavelength"] = torch::tensor({0.5}, torch::kFloat64);
  EXPECT_THROW(cloud->forward(conc, atm), c10::Error);
  atm["re"] = torch::tensor(10.0, torch::kFloat64);
  atm["refractive_index_real"] = torch::tensor(1.33, torch::kFloat64);
  EXPECT_THROW(cloud->forward(conc, atm), c10::Error);
}

TEST(TestMieWaterLiquid, Float32SmallParticleMatchesIndependentReference) {
  harp::species_weights = {18.015e-3};
  harp::MieWaterLiquid cloud(mie_options(1));
  auto conc = torch::tensor({{{0.01}}}, torch::kFloat32);
  std::map<std::string, torch::Tensor> atm;
  atm["wavelength"] = torch::tensor({100.0}, torch::kFloat32);
  atm["re"] = torch::tensor(0.1, torch::kFloat32);

  auto result = cloud->forward(conc, atm)[0][0][0];

  // Independent SciPy spherical-Bessel series at x=2*pi*0.1/100 using the
  // built-in Segelstein indices. The float64 implementation agrees.
  double constexpr extinction = 0.005301434466121953;
  double constexpr single_scattering_albedo = 2.847968832453763e-7;
  double constexpr asymmetry = 9.279330028961744e-6;
  EXPECT_NEAR(result[0].item<double>(), extinction, 2.0e-9);
  EXPECT_NEAR(result[1].item<double>(), single_scattering_albedo, 2.0e-11);
  EXPECT_NEAR(result[2].item<double>(), asymmetry, 2.0e-7);
  EXPECT_TRUE(torch::all(torch::isfinite(result)).item<bool>());
  EXPECT_GT(result[0].item<double>(), 0.0);
  EXPECT_GE(result[1].item<double>(), 0.0);
  EXPECT_LE(result[1].item<double>(), 1.0);
  EXPECT_GE(result[2].item<double>(), -1.0);
  EXPECT_LE(result[2].item<double>(), 1.0);
}

TEST_P(DeviceTest, MieWaterLiquidMatchesCpuReference) {
  harp::species_weights = {18.01528e-3};
  harp::MieWaterLiquid cloud(mie_options(2));

  auto tensor_options = torch::TensorOptions().dtype(dtype).device(device);
  auto conc = torch::full({2, 2, 1}, 0.01, tensor_options);
  std::map<std::string, torch::Tensor> atm;
  atm["wavelength"] = torch::tensor({0.5, 1.0}, tensor_options);
  atm["re"] = torch::full({2, 2}, 10.0, tensor_options);
  atm["water_density"] = torch::tensor(1000.0, tensor_options);
  atm["refractive_index_real"] = torch::tensor({1.33, 1.31}, tensor_options);
  atm["refractive_index_imag"] = torch::tensor({0.0, 1.0e-6}, tensor_options);

  auto result = cloud->forward(conc, atm);
  EXPECT_EQ(result.device().type(), device.type());
  ASSERT_EQ(result.sizes(), torch::IntArrayRef({2, 2, 2, 4}));
  EXPECT_TRUE(torch::all(torch::isfinite(result.cpu())).item<bool>());

  harp::MieWaterLiquid cpu_cloud(mie_options(2));
  auto cpu_conc = conc.cpu();
  std::map<std::string, torch::Tensor> cpu_atm;
  for (auto const& item : atm) {
    cpu_atm[item.first] = item.second.cpu();
  }
  auto expected = cpu_cloud->forward(cpu_conc, cpu_atm);
  EXPECT_TRUE(torch::allclose(result.cpu(), expected, 1.0e-5, 1.0e-7));
}

// A field of several radii, some repeated and out of order, with droplet-free
// cells among them: every cell returns what that cell alone returns, so each
// one reads the efficiencies of its own radius.
TEST_P(DeviceTest, MieWaterLiquidEveryCellReadsItsOwnRadius) {
  harp::species_weights = {18.01528e-3};
  int const nmom = 3;
  harp::MieWaterLiquid cloud(mie_options(nmom));

  auto tensor_options = torch::TensorOptions().dtype(dtype).device(device);
  auto conc = torch::tensor({{{0.01}, {0.0}, {0.03}}, {{0.02}, {0.01}, {0.0}}},
                            tensor_options);
  auto re =
      torch::tensor({{14.0, 4.0, 7.5}, {4.0, 20.0, 14.0}}, tensor_options);
  std::map<std::string, torch::Tensor> atm;
  atm["wavelength"] = torch::tensor({0.5, 2.0, 11.0}, tensor_options);
  atm["re"] = re;

  auto result = cloud->forward(conc, atm);
  ASSERT_EQ(result.sizes(), torch::IntArrayRef({3, 2, 3, 2 + nmom}));

  for (int col = 0; col < 2; ++col) {
    for (int lyr = 0; lyr < 3; ++lyr) {
      std::map<std::string, torch::Tensor> cell_atm;
      cell_atm["wavelength"] = atm["wavelength"];
      cell_atm["re"] = re[col][lyr];
      auto alone = cloud->forward(conc[col][lyr].view({1, 1, 1}), cell_atm);
      auto cell = result.select(1, col).select(1, lyr);
      EXPECT_TRUE(torch::equal(cell, alone.view({3, 2 + nmom})))
          << "column " << col << ", layer " << lyr;
      if (conc[col][lyr].item<double>() == 0.0) {
        EXPECT_TRUE(torch::all(cell == 0.0).item<bool>())
            << "column " << col << ", layer " << lyr;
      } else {
        EXPECT_TRUE(torch::all(cell.select(-1, 0) > 0.0).item<bool>())
            << "column " << col << ", layer " << lyr;
      }
    }
  }
}
