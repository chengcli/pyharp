#pragma once

// torch
#include <torch/nn/cloneable.h>
#include <torch/nn/module.h>
#include <torch/nn/modules/common.h>
#include <torch/nn/modules/container/any.h>

// arg
#include <harp/add_arg.h>

// according to:
// https://gkeyll.readthedocs.io/en/latest/dev/ssp-rk.html

namespace YAML {
class Node;
}  // namespace YAML

namespace harp {
struct IntegratorWeight {
  void report(std::ostream& os) const {
    os << "* wght0 = " << wght0() << "\n"
       << "* wght1 = " << wght1() << "\n"
       << "* wght2 = " << wght2() << "\n";
  }
  ADD_ARG(double, wght0) = 0.0;
  ADD_ARG(double, wght1) = 0.0;
  ADD_ARG(double, wght2) = 0.0;
};

struct IntegratorOptionsImpl {
  static std::shared_ptr<IntegratorOptionsImpl> create() {
    return std::make_shared<IntegratorOptionsImpl>();
  }
  static std::shared_ptr<IntegratorOptionsImpl> from_yaml(
      std::string const& filename, bool verbose = false);
  static std::shared_ptr<IntegratorOptionsImpl> from_yaml(
      YAML::Node const& node, bool verbose = false);

  std::shared_ptr<IntegratorOptionsImpl> clone() const {
    return std::make_shared<IntegratorOptionsImpl>(*this);
  }
  void report(std::ostream& os) const {
    os << "* type = " << type() << "\n"
       << "* cfl = " << cfl() << "\n"
       << "* tlim = " << tlim() << "\n"
       << "* nlim = " << nlim() << "\n"
       << "* ncycle_out = " << ncycle_out() << "\n"
       << "* max_redo = " << max_redo() << "\n"
       << "* verbose = " << verbose() << "\n";
  }

  ADD_ARG(std::string, type) = "rk3";
  ADD_ARG(double, cfl) = 0.9;
  ADD_ARG(double, tlim) = 1.e9;
  ADD_ARG(int, nlim) = -1;
  ADD_ARG(int, ncycle_out) = 1;
  ADD_ARG(int, max_redo) = 5;
  ADD_ARG(bool, verbose) = false;
};
using IntegratorOptions = std::shared_ptr<IntegratorOptionsImpl>;

class IntegratorImpl : public torch::nn::Cloneable<IntegratorImpl> {
 public:
  //! Create an `Integrator` from `opts`, registered as submodule `name` of `p`
  static std::shared_ptr<IntegratorImpl> create(
      IntegratorOptions const& opts, torch::nn::Module* p,
      std::string const& name = "intg");

  int current_redo = 0;

  //! options with which this `Integrator` was constructed
  IntegratorOptions options;

  //! weights for each stage
  std::vector<IntegratorWeight> stages;

  IntegratorImpl() : options(IntegratorOptionsImpl::create()) {}
  explicit IntegratorImpl(IntegratorOptions const& options);
  void reset() override;

  //! \brief check if the integration should stop
  bool stop(int steps, double current_time);

  //! \brief w0*u0 + w1*u1 + w2*u2, into `out` if given (may alias u1 only).
  //! FP32 with w0 + w1 = 1 (every stage here) uses the delta form
  //! u0 + (w1 (u1 - u0) + w2 u2), which leaves a state at rest exactly
  //! unchanged (the FP32 weights 1/3 + 2/3 = 1 + 3e-8 would drift it);
  //! FP64 is the weighted form bitwise (chengcli/pyharp#192)
  torch::Tensor forward(int stage, torch::Tensor u0, torch::Tensor u1,
                        torch::Tensor u2,
                        std::optional<torch::Tensor> out = std::nullopt);
};
TORCH_MODULE(Integrator);

}  // namespace harp

#undef ADD_ARG
