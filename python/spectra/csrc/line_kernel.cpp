// Voigt line-by-line cross sections: the model of
// line_kernel.voigt_cross_section, evaluated one line at a time so that memory
// does not grow with the line list.

#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <stdexcept>
#include <tuple>
#include <unordered_map>
#include <vector>

namespace py = pybind11;

namespace {

using Array = py::array_t<double, py::array::c_style | py::array::forcecast>;

constexpr double kInvSqrtPi = 0.56418958354775628695;
constexpr double kSqrtLn2 = 0.83255461115769775635;
// HAPI's hum1_wei: a rational far-wing form where |x| + y is at least this.
constexpr double kFarLimit = 15.0;

struct Broadener {
  double fraction;
  py::ssize_t gamma, n, delta;  // byte offsets in a record; delta < 0: no shift
};

template <typename T>
inline T load(const char* record, py::ssize_t offset) {
  T value;
  std::memcpy(&value, record + offset, sizeof(T));
  return value;
}

// Real part of the Faddeeva function by Weideman's rational expansion.
inline double weideman(double x, double y, double L, const double* a, int n) {
  const double r = L + y, den = r * r + x * x;
  const double ir = r / den, ii = x / den;
  const double zr = 2.0 * L * ir - 1.0, zi = 2.0 * L * ii;
  double pr = a[0], pi = 0.0;
  for (int j = 1; j < n; ++j) {
    const double next = pr * zr - pi * zi + a[j];
    pi = pr * zi + pi * zr;
    pr = next;
  }
  return 2.0 * (pr * (ir * ir - ii * ii) - 2.0 * pi * ir * ii) +
         ir * kInvSqrtPi;
}

inline double far_wing(double x, double y) {
  const double x2 = x * x, h = y * y + 0.5, r = h - x2;
  return kInvSqrtPi * y * (h + x2) / (r * r + 4.0 * y * y * x2);
}

inline double faddeeva(double x, double y, double L, const double* a, int n) {
  return std::abs(x) + y < kFarLimit ? weideman(x, y, L, a, n) : far_wing(x, y);
}

// Index of the first grid point above a value.
class GridSearch {
 public:
  GridSearch(const double* grid, py::ssize_t size) : grid_(grid), size_(size) {
    if (size < 2 || !(grid[size - 1] > grid[0])) return;
    const double step = (grid[size - 1] - grid[0]) / (size - 1);
    for (py::ssize_t j = 0; j < size; ++j)
      if (std::abs(grid[j] - (grid[0] + j * step)) > step) return;
    inverse_step_ = 1.0 / step;
  }

  py::ssize_t above(double value) const {
    if (inverse_step_ == 0.0)
      return std::upper_bound(grid_, grid_ + size_, value) - grid_;
    // A regular grid gives the index directly, up to rounding.
    const double guess = (value - grid_[0]) * inverse_step_;
    py::ssize_t j =
        guess <= 0.0
            ? 0
            : (guess >= size_ ? size_ : static_cast<py::ssize_t>(guess));
    while (j > 0 && grid_[j - 1] > value) --j;
    while (j < size_ && grid_[j] <= value) ++j;
    return j;
  }

  // The same, for an answer known to lie in [lo, hi].
  py::ssize_t above(double value, py::ssize_t lo, py::ssize_t hi) const {
    if (inverse_step_ == 0.0 || hi - lo < 64)
      return std::upper_bound(grid_ + lo, grid_ + hi, value) - grid_;
    return std::min(hi, std::max(lo, above(value)));
  }

 private:
  const double* grid_;
  py::ssize_t size_;
  double inverse_step_ = 0.0;
};

// Adds amplitude * K(x, y) - pedestal, clipped at zero with Clip, over [lo,
// hi).
template <bool Clip>
void add_line(const double* __restrict grid, double* __restrict sigma,
              py::ssize_t lo, py::ssize_t hi, const GridSearch& search,
              double center, double cte, double y, double amplitude,
              double pedestal, double L, const double* a, int n) {
  auto put = [&](py::ssize_t j, double value) {
    if (Clip) {
      value -= pedestal;
      value = value > 0.0 ? value : 0.0;
    }
    sigma[j] += value;
  };
  const double y2 = y * y, h = y2 + 0.5, scale = amplitude * kInvSqrtPi * y;
  auto wing = [&](py::ssize_t start, py::ssize_t stop) {
    for (py::ssize_t j = start; j < stop; ++j) {
      const double x = (grid[j] - center) * cte, x2 = x * x, r = h - x2;
      put(j, scale * (h + x2) / (r * r + 4.0 * y2 * x2));
    }
  };
  // [left, right) safely contains every point with |x| + y < kFarLimit.
  py::ssize_t left = lo, right = lo;
  if (y < kFarLimit) {
    const double reach = (kFarLimit - y) / cte;
    left = std::min(hi, std::max(lo, search.above(center - reach, lo, hi) - 1));
    right =
        std::max(left, std::min(hi, search.above(center + reach, lo, hi) + 1));
  }
  wing(lo, left);
  for (py::ssize_t j = left; j < right; ++j)
    put(j, amplitude * faddeeva((grid[j] - center) * cte, y, L, a, n));
  wing(right, hi);
}

// Adds the lines to sigma and returns how many passed the intensity threshold.
py::ssize_t accumulate_lines(
    const py::array& lines, const std::vector<py::ssize_t>& offsets,
    const std::vector<
        std::tuple<double, py::ssize_t, py::ssize_t, py::ssize_t>>& broadeners,
    const std::vector<std::tuple<int, double, double>>& isotopologues,
    const Array& grid, py::array_t<double, py::array::c_style> sigma,
    double temperature, double pressure, double threshold, double wing,
    bool subtract_wing_pedestal, double c2, double t_ref, double weideman_l,
    const Array& weideman_a) {
  if (lines.ndim() != 1 || grid.ndim() != 1 || sigma.ndim() != 1 ||
      sigma.size() != grid.size())
    throw std::invalid_argument(
        "lines, grid and sigma must be 1-D, and sigma as long as grid");
  if (offsets.size() != 5)
    throw std::invalid_argument(
        "offsets must hold molec_id, local_iso_id, nu, sw, elower");

  // molecule * 1000 + isotopologue -> Q(t_ref) / Q(T), Doppler HWHM / nu
  std::unordered_map<int, std::pair<double, double>> species;
  for (const auto& [key, q_ratio, doppler] : isotopologues)
    species[key] = {q_ratio, doppler};
  std::vector<Broadener> diluent;
  for (const auto& [fraction, gamma, n, delta] : broadeners)
    diluent.push_back({fraction, gamma, n, delta});

  const char* base = static_cast<const char*>(lines.data());
  const py::ssize_t n_lines = lines.size();
  const py::ssize_t stride = n_lines ? lines.strides(0) : 0;
  const double* wn = grid.data();
  const py::ssize_t n_grid = grid.size();
  double* out = sigma.mutable_data();
  const double* a = weideman_a.data();
  const int n_a = static_cast<int>(weideman_a.size());
  const double log_t = std::log(t_ref / temperature);
  py::ssize_t used = 0;

  py::gil_scoped_release release;
  const GridSearch search(wn, n_grid);
  int key = -1;
  double q_ratio = 0.0, doppler = 0.0;
  for (py::ssize_t i = 0; i < n_lines; ++i) {
    const char* record = base + i * stride;
    const double nu = load<double>(record, offsets[2]);
    const py::ssize_t lo = search.above(nu - wing);
    const py::ssize_t hi = search.above(nu + wing);
    if (lo >= hi) continue;
    const int line_key = load<std::int16_t>(record, offsets[0]) * 1000 +
                         load<std::int16_t>(record, offsets[1]);
    if (line_key != key) {
      const auto found = species.find(line_key);
      if (found == species.end())
        throw std::runtime_error("line of an isotopologue without data");
      key = line_key;
      q_ratio = found->second.first;
      doppler = found->second.second;
    }
    const double elower = load<double>(record, offsets[4]);
    const double at_t = std::exp(-c2 * elower / temperature) *
                        (1.0 - std::exp(-c2 * nu / temperature));
    const double at_ref =
        std::exp(-c2 * elower / t_ref) * (1.0 - std::exp(-c2 * nu / t_ref));
    const double strength =
        load<double>(record, offsets[3]) * q_ratio * at_t / at_ref;
    if (!(strength >= threshold)) continue;
    ++used;

    double gamma = 0.0, shift = 0.0;
    for (const auto& b : diluent) {
      gamma += b.fraction * load<double>(record, b.gamma) *
               std::exp(load<double>(record, b.n) * log_t) * pressure;
      if (b.delta >= 0)
        shift += b.fraction * load<double>(record, b.delta) * pressure;
    }
    const double cte = kSqrtLn2 / (nu * doppler);
    const double y = gamma * cte;
    const double amplitude = strength * cte * kInvSqrtPi;
    if (subtract_wing_pedestal) {
      const double pedestal =
          amplitude * faddeeva(wing * cte, y, weideman_l, a, n_a);
      add_line<true>(wn, out, lo, hi, search, nu + shift, cte, y, amplitude,
                     pedestal, weideman_l, a, n_a);
    } else {
      add_line<false>(wn, out, lo, hi, search, nu + shift, cte, y, amplitude,
                      0.0, weideman_l, a, n_a);
    }
  }
  return used;
}

// Reads "upper lower A ..." records.
class TransitionReader {
 public:
  TransitionReader(const char* begin, const char* end) : p_(begin), end_(end) {}

  bool next(std::int64_t* upper, std::int64_t* lower, double* einstein_a) {
    while (p_ < end_ && is_space(*p_)) ++p_;
    if (p_ == end_) return false;
    *upper = integer();
    *lower = integer();
    *einstein_a = real();
    while (p_ < end_ && *p_ != '\n') ++p_;
    return true;
  }

 private:
  static bool is_space(char c) {
    return c == ' ' || c == '\n' || c == '\r' || c == '\t';
  }
  static bool is_digit(char c) { return c >= '0' && c <= '9'; }

  void blanks() {
    while (p_ < end_ && (*p_ == ' ' || *p_ == '\t')) ++p_;
  }

  void finish() const {
    if (p_ < end_ && !is_space(*p_)) fail();
  }

  [[noreturn]] static void fail() {
    throw std::runtime_error("malformed ExoMol transition record");
  }

  std::int64_t integer() {
    blanks();
    if (p_ == end_ || !is_digit(*p_)) fail();
    std::int64_t value = 0;
    while (p_ < end_ && is_digit(*p_)) {
      if (value > 100000000000000000LL) fail();  // the next digit may overflow
      value = 10 * value + (*p_++ - '0');
    }
    finish();
    return value;
  }

  double real() {
    blanks();
    std::int64_t mantissa = 0;
    int exponent = 0, digits = 0;
    bool fraction = false;
    for (; p_ < end_ && (is_digit(*p_) || (*p_ == '.' && !fraction)); ++p_) {
      if (*p_ == '.') {
        fraction = true;
        continue;
      }
      ++digits;
      if (mantissa < 100000000000000000LL) {
        mantissa = 10 * mantissa + (*p_ - '0');
        exponent -= fraction;
      } else {
        exponent += !fraction;
      }
    }
    if (digits == 0) fail();
    if (p_ < end_ && (*p_ == 'e' || *p_ == 'E' || *p_ == 'd' || *p_ == 'D')) {
      ++p_;
      bool negative = false;
      if (p_ < end_ && (*p_ == '-' || *p_ == '+')) negative = *p_++ == '-';
      if (p_ == end_ || !is_digit(*p_)) fail();
      int power = 0;
      while (p_ < end_ && is_digit(*p_))
        power = std::min(10000, 10 * power + (*p_++ - '0'));
      exponent += negative ? -power : power;
    }
    finish();
    return static_cast<double>(mantissa) * power_of_ten(exponent);
  }

  static double power_of_ten(int exponent) {
    static const std::vector<double> table = [] {
      std::vector<double> values;
      for (int e = -330; e <= 308; ++e) values.push_back(std::pow(10.0, e));
      return values;
    }();
    if (exponent > 308) fail();
    return exponent < -330 ? 0.0 : table[exponent + 330];
  }

  const char* p_;
  const char* end_;
};

// Adds the ExoMol transitions in a block of text to sigma[node, grid point].
// A node is a (temperature index, pressure) pair, sorted by temperature.
// Returns the transitions read, those with grid points in reach and, of these,
// those that change J by more than two.
std::array<std::int64_t, 3> accumulate_transitions(
    const py::buffer& text, const Array& energy, const Array& degeneracy,
    const py::array_t<int, py::array::c_style>& two_j, const Array& boltzmann,
    const Array& strength_factor, const Array& doppler, const Array& width,
    const std::vector<std::pair<int, double>>& nodes, const Array& grid,
    py::array_t<double, py::array::c_style> sigma, double threshold,
    double wing, bool subtract_wing_pedestal, double weideman_l,
    const Array& weideman_a) {
  const py::buffer_info view = text.request();
  const std::int64_t n_states = energy.size();
  const py::ssize_t n_t = strength_factor.size(), n_grid = grid.size();
  if (view.itemsize != 1 || view.ndim != 1)
    throw std::invalid_argument("text must be a bytes-like object");
  if (degeneracy.size() != n_states || two_j.size() != n_states ||
      boltzmann.ndim() != 2 || boltzmann.shape(0) != n_states ||
      boltzmann.shape(1) != n_t || doppler.size() != n_t)
    throw std::invalid_argument("state arrays do not match");
  if (width.ndim() != 3 || width.shape(1) != 5 || width.shape(2) != n_t)
    throw std::invalid_argument("width must have shape (2J, 5, temperature)");
  if (sigma.ndim() != 2 || sigma.shape(1) != n_grid ||
      sigma.shape(0) != static_cast<py::ssize_t>(nodes.size()))
    throw std::invalid_argument("sigma must have shape (node, grid point)");
  std::vector<std::vector<std::pair<double, double*>>> pressures(n_t);
  double* out = sigma.mutable_data();
  for (std::size_t i = 0; i < nodes.size(); ++i)
    pressures.at(nodes[i].first).push_back({nodes[i].second, out + i * n_grid});

  const double *e = energy.data(), *g = degeneracy.data();
  const double *b = boltzmann.data(), *factor = strength_factor.data();
  const double *dop = doppler.data(), *w = width.data(), *wn = grid.data();
  const double* a = weideman_a.data();
  const int* jj = two_j.data();
  const int n_a = static_cast<int>(weideman_a.size());
  const py::ssize_t n_j = width.shape(0);
  // Far below any useful strength; keeps denormal numbers out of the loop.
  const double weakest = std::max(threshold, 1.0e-100);
  const char* begin = static_cast<const char*>(view.ptr);

  py::gil_scoped_release release;
  const GridSearch search(wn, n_grid);
  TransitionReader reader(begin, begin + view.size);
  std::int64_t upper, lower, read = 0, used = 0, odd = 0;
  double einstein_a;
  while (reader.next(&upper, &lower, &einstein_a)) {
    ++read;
    if (upper >= n_states || lower >= n_states || jj[upper] < 0 ||
        jj[lower] < 0)
      throw std::runtime_error(
          "a transition refers to a state missing from the .states file");
    const double nu = e[upper] - e[lower];
    if (!(nu > 0.0)) continue;
    const py::ssize_t lo = search.above(nu - wing);
    const py::ssize_t hi = search.above(nu + wing);
    if (lo >= hi) continue;
    ++used;
    if (jj[lower] >= n_j)
      throw std::runtime_error("a state has a J beyond the width table");
    int branch = (jj[upper] - jj[lower]) / 2 + 2;
    if (branch < 0 || branch > 4) {  // a mislabelled state; J only sets widths
      ++odd;
      branch = branch < 0 ? 0 : 4;
    }
    const double* gamma = w + (jj[lower] * 5 + branch) * n_t;
    const double *b_up = b + upper * n_t, *b_lo = b + lower * n_t;
    const double common = g[upper] * einstein_a / (nu * nu);
    for (py::ssize_t t = 0; t < n_t; ++t) {
      const double strength = common * factor[t] * (b_lo[t] - b_up[t]);
      if (!(strength >= weakest)) continue;
      const double cte = kSqrtLn2 / (nu * dop[t]);
      const double amplitude = strength * cte * kInvSqrtPi;
      for (const auto& [pressure, target] : pressures[t]) {
        const double y = gamma[t] * pressure * cte;
        if (subtract_wing_pedestal)
          add_line<true>(
              wn, target, lo, hi, search, nu, cte, y, amplitude,
              amplitude * faddeeva(wing * cte, y, weideman_l, a, n_a),
              weideman_l, a, n_a);
        else
          add_line<false>(wn, target, lo, hi, search, nu, cte, y, amplitude,
                          0.0, weideman_l, a, n_a);
      }
    }
  }
  return {read, used, odd};
}

}  // namespace

PYBIND11_MODULE(_line_kernel, m) {
  m.doc() = "Voigt line-by-line kernel used by line_engine='cpp'";
  m.def("accumulate_lines", &accumulate_lines, py::arg("lines"),
        py::arg("offsets"), py::arg("broadeners"), py::arg("isotopologues"),
        py::arg("grid"), py::arg("sigma").noconvert(), py::arg("temperature"),
        py::arg("pressure"), py::arg("threshold"), py::arg("wing"),
        py::arg("subtract_wing_pedestal"), py::arg("c2"), py::arg("t_ref"),
        py::arg("weideman_l"), py::arg("weideman_a"),
        "Add the cross section of the lines (cm^2/molecule) to sigma.");
  m.def("accumulate_transitions", &accumulate_transitions, py::arg("text"),
        py::arg("energy"), py::arg("degeneracy"), py::arg("two_j"),
        py::arg("boltzmann"), py::arg("strength_factor"), py::arg("doppler"),
        py::arg("width"), py::arg("nodes"), py::arg("grid"),
        py::arg("sigma").noconvert(), py::arg("threshold"), py::arg("wing"),
        py::arg("subtract_wing_pedestal"), py::arg("weideman_l"),
        py::arg("weideman_a"),
        "Add the cross sections of ExoMol transition records to sigma.");
}
