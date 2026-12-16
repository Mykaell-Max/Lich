#include <lich/srhd.hpp>

#include <algorithm>
#include <cmath>
#include <iomanip>
#include <iostream>
#include <limits>
#include <string_view>
#include <vector>

namespace {

using lich::Real;
using lich::srhd::Conserved;
using lich::srhd::GammaLaw;
using lich::srhd::Primitive;
using lich::srhd::Speeds;
using lich::srhd::Status;

struct Fixture {
  Primitive primitive;
  GammaLaw eos;
};

struct Diagnostics {
  Conserved conserved;
  Conserved flux[3];
  Speeds speeds[3];
  Primitive recovered;
  Real scaled_residual;
};

struct StressDiagnostics {
  Diagnostics values;
  lich::srhd::Recovery recovery;
};

bool close(Real actual, Real expected, Real tolerance, Real floor = 1e-12) {
  return std::isfinite(actual) &&
         std::abs(actual - expected) <= tolerance * std::max(std::abs(expected), floor);
}

bool check(bool condition, const char* label) {
  if (!condition) std::cerr << "FAIL " << label << '\n';
  return condition;
}

bool analytic_tests() {
  bool good = true;
  const GammaLaw eos{5.0 / 3.0};
  const Primitive rest{2.0, 0.0, 0.0, 0.0, 1.0};
  const auto pressure = lich::srhd::pressure_from_internal_energy(2.0, 0.75, eos);
  const auto epsilon = lich::srhd::specific_internal_energy(rest, eos);
  good &= check(pressure.status == Status::ok && close(pressure.value, 1.0, 1e-12) &&
                epsilon.status == Status::ok && close(epsilon.value, 0.75, 1e-12),
                "gamma-law EOS");
  const auto h = lich::srhd::specific_enthalpy(rest, eos);
  const auto cs = lich::srhd::sound_speed_squared(rest, eos);
  good &= check(h.status == Status::ok && close(h.value, 2.25, 1e-12), "enthalpy");
  good &= check(cs.status == Status::ok && close(cs.value, 10.0 / 27.0, 1e-12), "sound speed");
  const auto h_four_thirds = lich::srhd::specific_enthalpy(rest, {4.0 / 3.0});
  const auto cs_four_thirds = lich::srhd::sound_speed_squared(rest, {4.0 / 3.0});
  const auto h_two = lich::srhd::specific_enthalpy(rest, {2.0});
  const auto cs_two = lich::srhd::sound_speed_squared(rest, {2.0});
  good &= check(h_four_thirds.status == Status::ok &&
                close(h_four_thirds.value, 3.0, 1e-12) &&
                cs_four_thirds.status == Status::ok &&
                close(cs_four_thirds.value, 2.0 / 9.0, 1e-12) &&
                h_two.status == Status::ok && close(h_two.value, 2.0, 1e-12) &&
                cs_two.status == Status::ok && close(cs_two.value, 0.5, 1e-12),
                "additional gamma-law analytic states");
  const auto rest_u = lich::srhd::to_conserved(rest, eos);
  good &= check(rest_u.status == Status::ok && close(rest_u.value.D, 2.0, 1e-12) &&
                close(rest_u.value.Sx, 0.0, 1e-12) &&
                close(rest_u.value.tau, 1.5, 1e-12), "rest conversion");
  const Primitive moving{2.0, 0.6, 0.0, 0.0, 1.0};
  const auto u = lich::srhd::to_conserved(moving, eos);
  good &= check(u.status == Status::ok && close(u.value.D, 2.5, 1e-12) &&
                close(u.value.Sx, 4.21875, 1e-12) &&
                close(u.value.tau, 3.53125, 1e-12), "moving conversion");
  const auto recovered_analytic =
      lich::srhd::recover({2.5, 4.21875, 0.0, 0.0, 3.53125}, eos);
  good &= check(recovered_analytic.status == Status::ok &&
                close(recovered_analytic.value.rho, 2.0, 1e-12) &&
                close(recovered_analytic.value.vx, 0.6, 1e-12) &&
                close(recovered_analytic.value.p, 1.0, 1e-12),
                "independent analytic recovery");
  const auto f = lich::srhd::physical_flux(moving, eos, 0);
  good &= check(f.status == Status::ok && close(f.value.D, 1.5, 1e-12) &&
                close(f.value.Sx, 3.53125, 1e-12) &&
                close(f.value.tau, 2.71875, 1e-12), "physical flux x");
  const auto fy = lich::srhd::physical_flux(moving, eos, 1);
  good &= check(fy.status == Status::ok && close(fy.value.Sy, 1.0, 1e-12) &&
                close(fy.value.D, 0.0, 1e-12), "physical flux y");
  const auto waves = lich::srhd::characteristic_speeds(moving, eos, 0);
  const Real speed = std::sqrt(10.0 / 27.0);
  good &= check(waves.status == Status::ok &&
                close(waves.value.minus, (0.6 - speed) / (1.0 - 0.6 * speed), 1e-12) &&
                close(waves.value.plus, (0.6 + speed) / (1.0 + 0.6 * speed), 1e-12),
                "longitudinal eigenvalues");
  const Primitive reflected{2.0, -0.6, 0.0, 0.0, 1.0};
  const auto reflected_flux = lich::srhd::physical_flux(reflected, eos, 0);
  const auto reflected_waves = lich::srhd::characteristic_speeds(reflected, eos, 0);
  good &= check(reflected_flux.status == Status::ok &&
                close(reflected_flux.value.D, -f.value.D, 1e-12) &&
                close(reflected_flux.value.Sx, f.value.Sx, 1e-12) &&
                close(reflected_flux.value.tau, -f.value.tau, 1e-12) &&
                reflected_waves.status == Status::ok &&
                close(reflected_waves.value.minus, -waves.value.plus, 1e-12) &&
                close(reflected_waves.value.plus, -waves.value.minus, 1e-12),
                "reflection symmetry");
  const Primitive tangential{2.0, 0.3, 0.4, 0.0, 1.0};
  const auto tangential_waves = lich::srhd::characteristic_speeds(tangential, eos, 0);
  const long double c2 = 10.0L / 27.0L;
  const long double radical = std::sqrt(c2 * (1.0L - 0.25L) *
      (1.0L - 0.09L - 0.16L * c2));
  const long double denominator = 1.0L - 0.25L * c2;
  const Real left = static_cast<Real>((0.3L * (1.0L - c2) - radical) / denominator);
  const Real right = static_cast<Real>((0.3L * (1.0L - c2) + radical) / denominator);
  good &= check(tangential_waves.status == Status::ok &&
                close(tangential_waves.value.minus, left, 1e-12) &&
                close(tangential_waves.value.plus, right, 1e-12),
                "tangential eigenvalues");
  return good;
}

bool invalid_tests() {
  bool good = true;
  const GammaLaw eos{5.0 / 3.0};
  good &= check(lich::srhd::validate({0.0, 0.0, 0.0, 0.0, 1.0}, eos) ==
                Status::invalid_primitive, "zero density");
  good &= check(lich::srhd::validate({1.0, 0.0, 0.0, 0.0, 0.0}, eos) ==
                Status::invalid_primitive, "zero pressure");
  good &= check(lich::srhd::validate({1.0, 0.8, 0.8, 0.0, 1.0}, eos) ==
                Status::invalid_primitive, "superluminal velocity");
  good &= check(lich::srhd::validate({1.0, 0.0, 0.0, 0.0, 1.0}, {2.1}) ==
                Status::invalid_eos, "acausal gamma");
  good &= check(lich::srhd::validate({1.0, 0.0, 0.0, 0.0, 1.0}, {1.0}) ==
                Status::invalid_eos, "gamma lower bound");
  good &= check(lich::srhd::pressure_from_internal_energy(1.0, -1.0, eos).status ==
                Status::invalid_primitive, "negative internal energy");
  good &= check(lich::srhd::recover({1.0, 0.0, 0.0, 0.0, 0.0}, eos).status ==
                Status::invalid_conserved, "cold conserved boundary");
  good &= check(lich::srhd::recover({1.0, 2.0, 0.0, 0.0, 0.1}, eos).status ==
                Status::invalid_conserved, "inadmissible momentum");
  good &= check(lich::srhd::recover({-1.0, 0.0, 0.0, 0.0, 1.0}, eos).status ==
                Status::invalid_conserved, "negative D");
  const Real nan = std::numeric_limits<Real>::quiet_NaN();
  good &= check(lich::srhd::recover({1.0, nan, 0.0, 0.0, 1.0}, eos).status ==
                Status::nonfinite_input, "nonfinite conserved");
  good &= check(lich::srhd::physical_flux({1.0, 0.0, 0.0, 0.0, 1.0}, eos, 3).status ==
                Status::invalid_axis, "invalid axis");
  good &= check(lich::srhd::to_conserved({1e308, 0.0, 0.0, 0.0, 1e308}, eos).status ==
                Status::arithmetic_failure, "conserved overflow");
  return good;
}

bool device_invalid_tests() {
  const GammaLaw eos{5.0 / 3.0};
  constexpr int count = 4;
  Kokkos::View<Conserved*, lich::MemorySpace> states("invalid_states", count);
  Kokkos::View<int*, lich::MemorySpace> codes("invalid_codes", count);
  auto host_states = Kokkos::create_mirror_view(states);
  host_states(0) = {1.0, 0.0, 0.0, 0.0, 0.0};
  host_states(1) = {1.0, 2.0, 0.0, 0.0, 0.1};
  host_states(2) = {-1.0, 0.0, 0.0, 0.0, 1.0};
  host_states(3) = {1.0, 0.0, 0.0, 0.0,
                    std::numeric_limits<Real>::quiet_NaN()};
  Kokkos::deep_copy(states, host_states);
  Kokkos::parallel_for("invalid_recovery", Kokkos::RangePolicy<lich::ExecutionSpace>(0, count),
                       KOKKOS_LAMBDA(const int i) {
    codes(i) = static_cast<int>(lich::srhd::recover(states(i), eos).status);
  });
  const auto host_codes = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace{}, codes);
  return check(host_codes(0) == static_cast<int>(Status::invalid_conserved) &&
               host_codes(1) == static_cast<int>(Status::invalid_conserved) &&
               host_codes(2) == static_cast<int>(Status::invalid_conserved) &&
               host_codes(3) == static_cast<int>(Status::nonfinite_input),
               "device invalid states");
}

bool stress_tests(bool dump) {
  const GammaLaw eos{5.0 / 3.0};
  const Primitive cases[] = {
      {1e-12, 0.1, 0.0, 0.0, 1e-13},
      {1.0, 0.9999, 0.0, 0.0, 1.0},
      {1.0, 0.2, 0.0, 0.0, 1e-10},
      {1e-6, 0.5, 0.0, 0.0, 1e3}};
  constexpr int count = 4;
  Kokkos::View<Primitive*, lich::MemorySpace> device_cases("stress_cases", count);
  Kokkos::View<StressDiagnostics*, lich::MemorySpace> device_results("stress_results", count);
  auto host_cases = Kokkos::create_mirror_view(device_cases);
  for (int i = 0; i < count; ++i) host_cases(i) = cases[i];
  Kokkos::deep_copy(device_cases, host_cases);
  Kokkos::parallel_for("stress_recovery", Kokkos::RangePolicy<lich::ExecutionSpace>(0, count),
                       KOKKOS_LAMBDA(const int i) {
    const auto u = lich::srhd::to_conserved(device_cases(i), eos);
    Diagnostics values{};
    if (u.status != Status::ok) {
      const StressDiagnostics result{values, {u.status, {}, 0, 0.0}};
      device_results(i) = result;
      return;
    }
    values.conserved = u.value;
    for (int axis = 0; axis < 3; ++axis) {
      const auto flux = lich::srhd::physical_flux(device_cases(i), eos, axis);
      const auto speeds = lich::srhd::characteristic_speeds(device_cases(i), eos, axis);
      if (flux.status != Status::ok || speeds.status != Status::ok) {
        const StressDiagnostics result{values,
                                       {Status::arithmetic_failure, {}, 0, 0.0}};
        device_results(i) = result;
        return;
      }
      values.flux[axis] = flux.value;
      values.speeds[axis] = speeds.value;
    }
    const auto recovered = lich::srhd::recover(u.value, eos);
    values.recovered = recovered.value;
    values.scaled_residual = recovered.scaled_residual;
    const StressDiagnostics result{values, recovered};
    device_results(i) = result;
  });
  const auto host_results = Kokkos::create_mirror_view_and_copy(
      Kokkos::HostSpace{}, device_results);
  bool good = true;
  for (int i = 0; i < count; ++i) {
    const auto p = host_results(i).recovery;
    const bool pass = p.status == Status::ok &&
                      close(p.value.rho, cases[i].rho, 1e-6, 1e-20) &&
                      close(p.value.vx, cases[i].vx, 1e-6) &&
                      close(p.value.p, cases[i].p, 1e-6, 1e-20);
    std::cout << "stress=" << i << " backend=" << lich::ExecutionSpace::name()
              << " status=" << static_cast<int>(p.status)
              << " iterations=" << p.iterations << " residual=" << p.scaled_residual
              << " result=" << (pass ? "PASS" : "FAIL") << '\n';
    if (dump && pass) {
      const Diagnostics values = host_results(i).values;
      const auto emit_conserved = [](const Conserved& u) {
        std::cout << ' ' << u.D << ' ' << u.Sx << ' ' << u.Sy
                  << ' ' << u.Sz << ' ' << u.tau;
      };
      std::cout << "stress_state " << i << ' ' << eos.gamma << ' ' << cases[i].rho
                << ' ' << cases[i].vx << ' ' << cases[i].vy << ' ' << cases[i].vz
                << ' ' << cases[i].p;
      emit_conserved(values.conserved);
      for (const auto& flux : values.flux) emit_conserved(flux);
      for (const auto& waves : values.speeds)
        std::cout << ' ' << waves.minus << ' ' << waves.contact << ' ' << waves.plus;
      std::cout << ' ' << p.value.rho << ' ' << p.value.vx << ' '
                << p.value.vy << ' ' << p.value.vz << ' ' << p.value.p << '\n';
    }
    good &= pass;
  }
  return good;
}

std::vector<Fixture> fixtures() {
  std::vector<Fixture> values;
  values.push_back({{2.0, 0.6, 0.0, 0.0, 1.0}, {5.0 / 3.0}});
  values.push_back({{1.0, 0.0, 0.0, 0.0, 1.0}, {5.0 / 3.0}});
  for (int i = 0; i < 256; ++i) {
    const Real rho = std::pow(10.0, -6.0 + 9.0 * ((i * 37) % 256) / 255.0);
    const Real ratio = std::pow(10.0, -4.0 + 7.0 * ((i * 91) % 256) / 255.0);
    const Real vx = 0.98 * (2.0 * ((i * 29) % 256) / 255.0 - 1.0);
    const Real vy = 0.05 * (2.0 * ((i * 47) % 256) / 255.0 - 1.0);
    values.push_back({{rho, vx, vy, 0.0, rho * ratio}, {5.0 / 3.0}});
  }
  constexpr Real gammas[] = {4.0 / 3.0, 5.0 / 3.0, 2.0};
  for (const Real gamma : gammas) {
    for (int i = 0; i < 128; ++i) {
      const Real rho = std::pow(10.0, -4.0 + 6.0 * ((i * 37) % 128) / 127.0);
      const Real ratio = std::pow(10.0, -3.0 + 5.0 * ((i * 53) % 128) / 127.0);
      const Real vx = 0.65 * (2.0 * ((i * 29) % 128) / 127.0 - 1.0);
      const Real vy = 0.20 * (2.0 * ((i * 47) % 128) / 127.0 - 1.0);
      const Real vz = 0.15 * (2.0 * ((i * 71) % 128) / 127.0 - 1.0);
      values.push_back({{rho, vx, vy, vz, rho * ratio}, {gamma}});
    }
  }
  return values;
}

bool roundtrip_tests(bool dump) {
  const auto originals = fixtures();
  const int count = static_cast<int>(originals.size());
  Kokkos::View<Fixture*, lich::MemorySpace> inputs("inputs", count);
  Kokkos::View<Diagnostics*, lich::MemorySpace> outputs("outputs", count);
  Kokkos::View<int*, lich::MemorySpace> statuses("statuses", count);
  auto host_inputs = Kokkos::create_mirror_view(inputs);
  for (int i = 0; i < count; ++i) host_inputs(i) = originals[i];
  Kokkos::deep_copy(inputs, host_inputs);
  Kokkos::parallel_for("srhd_roundtrip", Kokkos::RangePolicy<lich::ExecutionSpace>(0, count),
                       KOKKOS_LAMBDA(const int i) {
    const Fixture fixture = inputs(i);
    Diagnostics record{};
    const auto u = lich::srhd::to_conserved(fixture.primitive, fixture.eos);
    if (u.status != Status::ok) {
      statuses(i) = static_cast<int>(u.status);
      return;
    }
    record.conserved = u.value;
    for (int axis = 0; axis < 3; ++axis) {
      const auto flux = lich::srhd::physical_flux(fixture.primitive, fixture.eos, axis);
      const auto speeds = lich::srhd::characteristic_speeds(fixture.primitive, fixture.eos, axis);
      if (flux.status != Status::ok || speeds.status != Status::ok) {
        statuses(i) = static_cast<int>(Status::arithmetic_failure);
        return;
      }
      record.flux[axis] = flux.value;
      record.speeds[axis] = speeds.value;
    }
    const auto recovered = lich::srhd::recover(u.value, fixture.eos);
    statuses(i) = static_cast<int>(recovered.status);
    record.recovered = recovered.value;
    record.scaled_residual = recovered.scaled_residual;
    outputs(i) = record;
  });
  const auto host_outputs = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace{}, outputs);
  const auto host_statuses = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace{}, statuses);
  bool good = true;
  Real max_scaled_error = 0.0;
  const auto emit_conserved = [](const Conserved& u) {
    std::cout << ' ' << u.D << ' ' << u.Sx << ' ' << u.Sy
              << ' ' << u.Sz << ' ' << u.tau;
  };
  for (int i = 0; i < count; ++i) {
    if (host_statuses(i) != static_cast<int>(Status::ok)) {
      std::cerr << "FAIL recovery fixture=" << i << " status=" << host_statuses(i) << '\n';
      good = false;
      continue;
    }
    const Diagnostics record = host_outputs(i);
    const Primitive actual = record.recovered, expected = originals[i].primitive;
    const GammaLaw eos = originals[i].eos;
    const Real components_a[] = {actual.rho, actual.vx, actual.vy, actual.vz, actual.p};
    const Real components_e[] = {expected.rho, expected.vx, expected.vy, expected.vz, expected.p};
    for (int j = 0; j < 5; ++j) {
      const Real scale = std::max(std::abs(components_e[j]), 1e-10);
      const Real error = std::abs(components_a[j] - components_e[j]) / scale;
      max_scaled_error = std::max(max_scaled_error, error);
      if (!std::isfinite(error) || error > 1e-9) {
        std::cerr << "FAIL roundtrip fixture=" << i << " component=" << j
                  << " error=" << error << '\n';
        good = false;
      }
    }
    const auto reconserved = lich::srhd::to_conserved(actual, eos);
    const auto original_u = lich::srhd::to_conserved(expected, eos);
    good &= check(reconserved.status == Status::ok && original_u.status == Status::ok &&
                  close(reconserved.value.D, original_u.value.D, 1e-9) &&
                  close(reconserved.value.Sx, original_u.value.Sx, 1e-9) &&
                  close(reconserved.value.Sy, original_u.value.Sy, 1e-9) &&
                  close(reconserved.value.Sz, original_u.value.Sz, 1e-9) &&
                  close(reconserved.value.tau, original_u.value.tau, 1e-9), "U-P-U");
    for (int axis = 0; axis < 3; ++axis) {
      const Speeds waves = record.speeds[axis];
      if (!(std::isfinite(waves.minus) && std::isfinite(waves.contact) &&
            std::isfinite(waves.plus) && waves.minus > -1.0 &&
            waves.plus < 1.0 && waves.minus < waves.contact &&
            waves.contact < waves.plus)) {
        std::cerr << "FAIL speeds fixture=" << i << " axis=" << axis << '\n';
        good = false;
      }
    }
    if (dump) {
      const Primitive input = originals[i].primitive;
      std::cout << "state " << i << ' ' << eos.gamma << ' ' << input.rho << ' '
                << input.vx << ' ' << input.vy << ' ' << input.vz << ' ' << input.p;
      emit_conserved(record.conserved);
      for (const auto& flux : record.flux) emit_conserved(flux);
      for (const auto& waves : record.speeds)
        std::cout << ' ' << waves.minus << ' ' << waves.contact << ' ' << waves.plus;
      std::cout << ' ' << actual.rho << ' ' << actual.vx << ' '
                << actual.vy << ' ' << actual.vz << ' ' << actual.p << '\n';
    }
    if (!std::isfinite(record.scaled_residual) || record.scaled_residual > 1e-12) {
      std::cerr << "FAIL residual fixture=" << i << '\n';
      good = false;
    }
  }
  std::cout << "M2 U01-U03 backend=" << lich::ExecutionSpace::name()
            << " fixtures=" << count << " max_scaled_error=" << max_scaled_error
            << " result=" << (good ? "PASS" : "FAIL") << '\n';
  return good;
}

}  // namespace

int main(int argc, char* argv[]) {
  const bool dump = argc == 2 && std::string_view(argv[1]) == "--dump";
  if (argc > 1 && !dump) return 2;
  Kokkos::initialize(argc, argv);
  int result = 1;
  {
    std::cout << std::setprecision(17);
    bool good = analytic_tests();
    good &= invalid_tests();
    good &= device_invalid_tests();
    good &= stress_tests(dump);
    good &= roundtrip_tests(dump);
    result = good ? 0 : 1;
  }
  Kokkos::finalize();
  return result;
}
