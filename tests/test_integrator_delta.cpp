// Integrator::forward (chengcli/pyharp#192): for an FP32 state with
// w0 + w1 = 1 (every stage of rk1, rk2, rk3 and rk3s4) the stage combine is
// the delta form u0 + (w1 (u1 - u0) + w2 u2), so a state at rest (u1 = u0,
// u2 = 0) stays exactly at rest; FP64 keeps the weighted form bitwise. One
// test, parametrized over device and dtype: the FP64 row asserts the combine
// is bitwise identical to the old weighted form on the same stage inputs, the
// FP32 row asserts a state at rest comes out exactly at rest, for every stage
// of every scheme, in both the allocating and the out= variants.

// gtest
#include <gtest/gtest.h>

// harp
#include <harp/integrator/integrator.hpp>

// tests
#include "device_testing.hpp"

TEST_P(DeviceTest, stage_combine_fp64_weighted_bitwise_fp32_rest_exact) {
  for (auto kind : {"rk1", "rk2", "rk3", "rk3s4"}) {
    auto opts = harp::IntegratorOptionsImpl::create();
    opts->type(kind);
    harp::Integrator intg(opts);
    torch::manual_seed(7);
    auto options = torch::device(device).dtype(dtype);
    auto u0 = torch::randn({5, 1, 32, 64}, options) * 1.0e5;
    auto u2 = torch::randn({5, 1, 32, 64}, options) * 1.0e-3;
    auto u1 = u0 + torch::randn({5, 1, 32, 64}, options);
    for (int s = 0; s < static_cast<int>(intg->stages.size()); ++s) {
      auto const& w = intg->stages.at(s);
      ASSERT_NEAR(w.wght0() + w.wght1(), 1., 1.e-14) << kind << " stage " << s;
      if (dtype == torch::kFloat64) {
        // the old weighted form, bitwise
        auto expected = w.wght0() * u0 + w.wght1() * u1 + w.wght2() * u2;
        EXPECT_TRUE(torch::equal(intg->forward(s, u0, u1, u2), expected))
            << kind << " stage " << s;
        auto out = u1.clone();
        intg->forward(s, u0, out, u2, out);
        EXPECT_TRUE(torch::equal(out, expected)) << kind << " stage " << s;
      } else {
        // a state at rest stays exactly at rest
        auto zero = torch::zeros_like(u2);
        EXPECT_TRUE(torch::equal(intg->forward(s, u0, u0, zero), u0))
            << kind << " stage " << s;
        auto rest = u0.clone();
        intg->forward(s, u0, rest, zero, rest);
        EXPECT_TRUE(torch::equal(rest, u0)) << kind << " stage " << s;
      }
    }
  }
}

int main(int argc, char** argv) {
  ::testing::InitGoogleTest(&argc, argv);
  return RUN_ALL_TESTS();
}
