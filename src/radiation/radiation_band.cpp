// yaml
#include <yaml-cpp/yaml.h>

// disort
#include <disort/index.h>

// harp
#include <harp/opacity/fourcolumn.hpp>
#include <harp/opacity/helios.hpp>
#include <harp/opacity/jit_opacity.hpp>
#include <harp/opacity/molecule_cia.hpp>
#include <harp/opacity/molecule_line.hpp>
#include <harp/opacity/multiband.hpp>
#include <harp/opacity/opacity_formatter.hpp>
#include <harp/opacity/picaso_ck.hpp>
#include <harp/opacity/rayleigh.hpp>
#include <harp/opacity/respq_table.hpp>
#include <harp/opacity/water_cloud_temperature.hpp>
#include <harp/opacity/water_ice_fu96_98.hpp>
#include <harp/opacity/water_liquid_mie.hpp>
#include <harp/opacity/wavetemp.hpp>
#include <harp/utils/layer2level.hpp>
#include <harp/utils/parse_yaml_input.hpp>
#include <harp/utils/read_var_pt.hpp>
#include <harp/utils/strings.hpp>

#include "band_accumulate.hpp"
#include "disort_config.hpp"
#include "flux_utils.hpp"
#include "get_direction_grids.hpp"
#include "parse_radiation_direction.hpp"
#include "radiation.hpp"
#include "radiation_band.hpp"
#include "radiation_formatter.hpp"

namespace harp {

namespace {

std::vector<double> to_vector(torch::Tensor const& tensor) {
  auto data = tensor.to(torch::kCPU, torch::kFloat64).contiguous();
  return std::vector<double>(data.data_ptr<double>(),
                             data.data_ptr<double>() + data.numel());
}

}  // namespace

RadiationBandOptions RadiationBandOptionsImpl::from_yaml(
    std::string const& filename, std::string const& bd_name) {
  auto config = YAML::LoadFile(filename);
  auto op = std::make_shared<RadiationBandOptionsImpl>();

  // band configuration
  TORCH_CHECK(config["bands"], "'bands' not found in ", filename);

  YAML::Node band;
  bool found = false;
  for (auto const& bd : config["bands"]) {
    auto name = bd["name"].as<std::string>();
    if (name == bd_name) {
      band = static_cast<YAML::Node>(bd);
      found = true;
      break;
    }
  }

  TORCH_CHECK(found, "band ", bd_name, " not found in ", filename);
  op->verbose(band["verbose"].as<bool>(false));

  TORCH_CHECK(band["opacities"], "opacities not found in band ", bd_name);

  for (auto const& opa : band["opacities"]) {
    std::string op_name = opa.as<std::string>();
    if (op->verbose()) {
      std::cout << "  Loading opacity '" << op_name << "' for band '" << bd_name
                << "'..." << std::endl;
    }
    op->opacities()[op_name] =
        OpacityOptionsImpl::from_yaml(filename, op_name, bd_name);
  }

  auto [wmin, wmax] = parse_wave_range(band);
  if (op->verbose()) {
    std::cout << "  Wavenumber range: " << wmin << " - " << wmax << " cm-1"
              << std::endl;
  }

  // number of radiation waves
  TORCH_CHECK(band["nwave"], "'nwave' not found in band ", bd_name);
  op->nwave(band["nwave"].as<int>());
  if (op->verbose()) {
    std::cout << "  Number of waves: " << op->nwave() << std::endl;
  }

  // number of radiation streams (default 4)
  op->nstr(band["nstr"].as<int>(4));
  if (op->verbose()) {
    std::cout << "  Number of streams: " << op->nstr() << std::endl;
  }

  // number of columns and layers
  TORCH_CHECK(config["geometry"], "'geometry' not found in ", filename);
  TORCH_CHECK(config["geometry"]["cells"], "'cells' not found in geometry");
  auto cells = config["geometry"]["cells"];
  TORCH_CHECK(cells["nx1"], "'nx1' not found in cells");

  op->nlyr(cells["nx1"].as<int>());
  op->ncol(cells["nx2"].as<int>(1) * cells["nx3"].as<int>(1));

  op->name(bd_name);

  TORCH_CHECK(band["solver"], "'solver' not found in band ", bd_name);

  op->solver_name(band["solver"].as<std::string>());
  if (op->solver_name() == "disort") {
    op->disort() =
        create_disort_config(op->nwave(), op->ncol(), op->nlyr(), op->nstr());
    op->disort()->header("running disort " + bd_name);
    op->set_wave_lower(std::vector<double>(op->nwave(), wmin));
    op->set_wave_upper(std::vector<double>(op->nwave(), wmax));
    if (band["flags"]) {
      op->disort()->flags(trim_copy(band["flags"].as<std::string>()));
    }
    if (op->verbose()) {
      std::cout << "  Solver flags: " << op->disort()->flags() << std::endl;
    }
  } else if (op->solver_name() == "toon") {
    op->toon() = ToonMcKay89OptionsImpl::create();
    if (band["flags"]) {
      op->toon()->flags(trim_copy(band["flags"].as<std::string>()));
    }
    if (band["toon"]) {
      auto const toon = band["toon"];
      op->toon()->top_emission_flag(
          toon["top_emission_flag"].as<int>(op->toon()->top_emission_flag()));
      op->toon()->btop_factor(
          toon["btop_factor"].as<double>(op->toon()->btop_factor()));
      if (toon["flags"]) {
        op->toon()->flags(trim_copy(toon["flags"].as<std::string>()));
      }
      std::vector<std::string> legacy_flags;
      if (toon["zenith_correction"].as<bool>(false)) {
        legacy_flags.push_back("zenith_correction");
      }
      if (toon["hard_surface"].as<bool>(false)) {
        legacy_flags.push_back("hard_surface");
      }
      if (toon["delta_eddington_lw"].as<bool>(false)) {
        legacy_flags.push_back("delta_eddington_lw");
      }
      if (!legacy_flags.empty()) {
        auto flags = op->toon()->flags();
        for (auto const& flag : legacy_flags) {
          if (!flags.empty()) {
            flags += ",";
          }
          flags += flag;
        }
        op->toon()->flags(flags);
      }
    }
    TORCH_CHECK_NOT_IMPLEMENTED(
        !op->toon()->zenith_correction(),
        "ToonMcKay89 option 'zenith_correction' is not implemented: the "
        "solver uses one umu0 per column, without a per-level spherical "
        "correction; remove it from the flags");
    op->set_wave_lower(std::vector<double>(op->nwave(), wmin));
    op->set_wave_upper(std::vector<double>(op->nwave(), wmax));
  } else if (op->solver_name() == "twostr") {
    TORCH_CHECK_NOT_IMPLEMENTED(
        false, "solver 'twostr' is not implemented; use 'disort' or 'toon'");
  } else {
    TORCH_CHECK(false, "unknown solver: ", op->solver_name());
  }

  return op;
}

RadiationBandImpl::RadiationBandImpl(RadiationBandOptions const& options_)
    : options(options_) {
  reset();
}

void RadiationBandImpl::reset() {
  auto str = options->outdirs();
  torch::Tensor ray_out;
  if (!str.empty()) {
    ray_out = parse_radiation_directions(str);
  }

  // create opacities
  int nmax_prop = 1;
  int nrespq = 0;

  for (auto const& [name, op] : options->opacities()) {
    if (op->type() == "jit") {
      opacities[name] = torch::nn::AnyModule(JITOpacity(op));
      nmax_prop = std::max(nmax_prop, 2 + op->nmom());
    } else if (op->type() == "molecule-line") {
      auto a = MoleculeLine(op);
      nmax_prop = std::max(nmax_prop, 1);
      opacities[name] = torch::nn::AnyModule(a);
    } else if (op->type() == "molecule-cia") {
      auto a = MoleculeCIA(op);
      nmax_prop = std::max(nmax_prop, 1);
      opacities[name] = torch::nn::AnyModule(a);
    } else if (op->type() == "multiband-ck") {
      auto a = MultiBand(op);
      nmax_prop = std::max(nmax_prop, 1);
      opacities[name] = torch::nn::AnyModule(a);
    } else if (op->type() == "picaso-ck") {
      auto a = PicasoCK(op);
      nmax_prop = std::max(nmax_prop, 1);
      opacities[name] = torch::nn::AnyModule(a);
    } else if (op->type() == "respq-table") {
      auto a = RespqTable(op);
      nmax_prop = std::max(nmax_prop, a->scattering_moments() == 0
                                          ? 1
                                          : 2 + a->scattering_moments());
      opacities[name] = torch::nn::AnyModule(a);
      ++nrespq;
    } else if (op->type() == "wavetemp") {
      auto a = WaveTemp(op);
      nmax_prop = std::max(nmax_prop, 1);
      opacities[name] = torch::nn::AnyModule(a);
    } else if (op->type() == "fourcolumn") {
      auto a = FourColumn(op);
      nmax_prop = std::max(nmax_prop, 2 + a->options->nmom());
      opacities[name] = torch::nn::AnyModule(a);
    } else if (op->type() == "rayleigh") {
      auto a = Rayleigh(op);
      nmax_prop = std::max(nmax_prop, 2 + a->options->nmom());
      opacities[name] = torch::nn::AnyModule(a);
    } else if (op->type() == "water-ice-fu96-98") {
      auto a = FuWaterIce(op);
      nmax_prop = std::max(nmax_prop, 2 + a->options->nmom());
      opacities[name] = torch::nn::AnyModule(a);
    } else if (op->type() == "water-liquid-mie") {
      auto a = MieWaterLiquid(op);
      nmax_prop = std::max(nmax_prop, 2 + a->options->nmom());
      opacities[name] = torch::nn::AnyModule(a);
    } else if (op->type() == "water-cloud-temperature-switch") {
      auto a = TemperatureSwitchWaterCloud(op);
      nmax_prop = std::max(nmax_prop, 2 + a->options->nmom());
      opacities[name] = torch::nn::AnyModule(a);
    } else if (op->type() == "helios") {
      auto a = Helios(op);
      nmax_prop = std::max(nmax_prop, 1);
      opacities[name] = torch::nn::AnyModule(a);
    } else {
      TORCH_CHECK(false, "Unknown opacity type: ", op->type());
    }
    register_module(name, opacities[name].ptr());
  }
  if (nrespq > 0) {
    TORCH_CHECK(nrespq == 1 && opacities.size() == 1,
                "A respq-table must be the band's only opacity source");
    TORCH_CHECK(options->wavenumber().empty() && options->weight().empty(),
                "A respq-table supplies the band quadrature");
    auto const& table = opacities.begin()->second.get<RespqTableImpl>();
    TORCH_CHECK(options->nwave() == table.wavenumber.numel(),
                "band nwave must match the respq-table point count");
    options->wavenumber(to_vector(table.wavenumber))
        .weight(to_vector(table.weights))
        .set_wave_lower(to_vector(table.wave_lower))
        .set_wave_upper(to_vector(table.wave_upper));
  }
  if (options->solver_name() == "toon") nmax_prop = std::max(nmax_prop, 3);

  // create rtsolver
  auto [uphi, umu] = get_direction_grids<double>(ray_out);
  if (options->solver_name() == "jit") {
    // rtsolver = options->user().clone();
    register_module("solver", rtsolver.ptr());
  } else if (options->solver_name() == "disort") {
    rtsolver = torch::nn::AnyModule(disort::Disort(options->disort()));
    register_module("solver", rtsolver.ptr());
  } else if (options->solver_name() == "toon") {
    rtsolver = torch::nn::AnyModule(ToonMcKay89(options->toon()));
    register_module("solver", rtsolver.ptr());
  } else {
    TORCH_CHECK_NOT_IMPLEMENTED(
        options->solver_name() != "twostr",
        "solver 'twostr' is not implemented; use 'disort' or 'toon'");
    TORCH_CHECK(false, "Unknown solver: ", options->solver_name());
  }

  // check either wavenumber or weight is set
  TORCH_CHECK(options->wavenumber().size() > 0 || options->weight().size() > 0,
              "Either 'wavenumber' or 'weight' must be set in band ",
              options->name());

  // create optical properties holder
  prop =
      register_buffer("prop", torch::zeros({options->nwave(), options->ncol(),
                                            options->nlyr(), nmax_prop},
                                           torch::kFloat64));

  // create bin spectrum holder
  spectrum = register_buffer("spectrum", torch::tensor({0.}, torch::kFloat64));
}

torch::Tensor RadiationBandImpl::forward(
    torch::Tensor conc, torch::Tensor dz,
    std::map<std::string, torch::Tensor>* bc,
    std::map<std::string, torch::Tensor>* kwargs) {
  int ncol = conc.size(0);
  int nlyr = conc.size(1);

  // check if dimensions are consistent
  if (dz.dim() > 1) {
    TORCH_CHECK(dz.size(0) == ncol, "'dz' size(", dz.size(0),
                ") inconsistent with 'conc' ncol(", ncol, ")");
  }
  TORCH_CHECK(dz.size(-1) == nlyr, "'dz' size(", dz.size(-1),
              ") inconsistent with 'conc' nlyr(", nlyr, ")");
  TORCH_CHECK(options->ncol() == ncol, "'conc' ncol(", ncol,
              ") inconsistent with options ncol(", options->ncol(), ")");
  TORCH_CHECK(options->nlyr() == nlyr, "'conc' nlyr(", nlyr,
              ") inconsistent with options nlyr(", options->nlyr(), ")");

  // add wavelength or wavenumber to kwargs, overwrite existing values
  int nwave = 0;
  if (options->wavenumber().size() > 0) {
    (*kwargs)["wavenumber"] =
        torch::tensor(options->wavenumber(), conc.options());
    (*kwargs)["wavelength"] = 1.e4 / (*kwargs)["wavenumber"];
    nwave = options->wavenumber().size();
  } else {
    nwave = options->weight().size();
  }
  if (options->verbose()) {
    std::cout << "  Calculating " << nwave << " waves..." << std::endl;
  }

  // check nwave consistency
  TORCH_CHECK(nwave == options->nwave(),
              "'nwave' inconsistent with options nwave(", options->nwave(),
              "), got ", nwave);

  prop.zero_();

  // Sum the attenuation, the attenuation-weighted single scattering albedo
  // and the attenuation- and albedo-weighted phase moments over the sources.
  // The attenuation is summed in its own array, one value per cell, so that
  // an absorbing source does not pass over every property row; the rows
  // receive it below, as optical thickness.
  auto extinction = torch::zeros(prop.sizes().slice(0, 3), prop.options());
  for (auto& [aname, a] : opacities) {
    accumulate_opacity(extinction, prop, a.forward(conc, *kwargs));
    if (options->verbose()) {
      std::cout << "  Calculating opacity contribution from: " << aname
                << std::endl;
    }
  }

  // Average the phase moments and the single scattering albedo, and turn the
  // attenuation coefficients into optical thickness.
  //
  // Conservative scattering is degenerate for both solvers: it makes
  // cDISORT's eigenproblem singular, and it makes Toon form g1 == g2, which
  // returns NaN for every level of the column once the layer is also
  // forward-peaked. A band of Rayleigh plus cloud reaches it whenever the gas
  // absorption in a bin underflows. Keep the physical opacity source
  // conservative, but regularize the solver input by a dtype-appropriate
  // distance from unity.
  auto const ssa_margin =
      prop.scalar_type() == torch::kFloat64 ? 1.0e-12 : 1.0e-6;
  finish_band_properties(prop, extinction, dz, 1.0 - ssa_margin);
  if (options->verbose()) {
    std::cout << "  Averaged the optical properties and converted attenuation "
                 "coefficients to optical thickness."
              << std::endl;
  }

  // run rt solver
  bool use_planck =
      options->solver_name() != "toon" || options->toon()->planck();
  if (use_planck && kwargs->find("tempf") != kwargs->end()) {
    int nlyr = prop.size(-2);
    int nlev = kwargs->at("tempf").size(-1);
    TORCH_CHECK(nlev == nlyr + 1, "'tempf' size must be nlyr + 1 = ", nlyr + 1,
                ", got ", nlev);
    // positivity check
    if (torch::any(kwargs->at("tempf") < 0).item<bool>()) {
      TORCH_CHECK(false, "Negative values found in 'tempf'");
    }

    spectrum.set_(rtsolver.forward(prop, bc, options->name(),
                                   std::make_optional(kwargs->at("tempf"))));
    if (options->verbose()) {
      std::cout << "  Done running rt solver with level temperatures."
                << std::endl;
    }
  } else if (use_planck && kwargs->find("temp") != kwargs->end()) {
    Layer2LevelOptions l2l;
    l2l.order(options->l2l_order());
    l2l.lower(kExtrapolate).upper(kExtrapolate).check_positivity(true);
    spectrum.set_(rtsolver.forward(
        prop, bc, options->name(),
        std::make_optional(layer2level(dz, kwargs->at("temp"), l2l))));

    if (options->verbose()) {
      std::cout
          << "  Done running rt solver with interpolated layer temperatures."
          << std::endl;
    }
  } else {
    if (options->verbose()) {
      std::cout << "  No temperatures provided" << std::endl;
    }

    spectrum.set_(rtsolver.forward(prop, bc, options->name()));

    if (options->verbose()) {
      std::cout << "  Done running rt solver without temperatures."
                << std::endl;
    }
  }

  // accumulate flux from flux spectrum
  torch::Tensor result;
  if (options->weight().size() > 0) {
    // A weighted band sums the points with the weights as given. They are not
    // normalized here and need not sum to 1: the examples use g-point weights
    // that sum to 1 within each sub-band (example_sonora_2020_flux.py) and
    // bin widths in cm^-1 (jupiter_1d_rt.cpp, run_sub_neptune_rt.py), so
    // their meaning must match the wave_lower and wave_upper of the points.
    result = sum_spectrum(spectrum,
                          torch::tensor(options->weight(), spectrum.options()),
                          "weight");
  } else {
    // Every spectral point solves the band with its own optical properties
    // and the Planck source integrated over the band (wave_lower and
    // wave_upper are the band limits), so each point's flux is already a band
    // flux, and fbeam [W/m^2] is the band's beam irradiance at each point.
    // Average them over the wavenumber grid: the trapezoid weights divided by
    // their signed sum, the last minus the first wavenumber, sum to 1 for an
    // ascending and a descending grid alike, so a beam of 1 W/m^2 returns
    // 1 W/m^2. Integrating them over wavenumber would multiply the band flux
    // by the band width.
    auto wave = torch::tensor(options->wavenumber(), spectrum.options());
    int npoint = wave.size(0);
    double span = npoint > 1 ? (wave[npoint - 1] - wave[0]).item<double>() : 0.;
    if (npoint == 1) {
      result = spectrum[0];
    } else if (span != 0.) {
      result = sum_spectrum(spectrum, wave, "wavenumber") / span;
    } else {
      result = spectrum.mean(0);
    }
  }
  // Ensure a uniform 4-channel layout [up, down, mid_up, mid_down] across all
  // bands so band fluxes can be summed regardless of solver. The Toon solver
  // already emits 4 channels (level + layer-midpoint). Other solvers (disort,
  // beer-lambert) emit 2 (level only); duplicate the level channels into the
  // midpoint slots so their midpoint net flux falls back to the level net flux
  // (harmless: only the 1D RCE reads the midpoint, and it uses Toon bands).
  if (result.size(-1) < 4) {
    result = torch::cat({result, result}, -1);
  }
  return result;
}

void RadiationBandImpl::pretty_print(std::ostream& out) const {
  out << "RadiationBand: " << options->name() << std::endl;
  out << "Absorbers: (";
  for (auto const& [name, _] : opacities) {
    out << name << ", ";
  }
  out << ")" << std::endl;
  out << std::endl << "Solver: " << options->solver_name();
}

}  // namespace harp
