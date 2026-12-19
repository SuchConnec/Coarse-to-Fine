// Included in an isolated C64R1 bridge. The production Engine is kept intact.
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <fstream>
#include <iomanip>
#include <stdexcept>
#include <string>

namespace w01_inference {
using Clock = std::chrono::steady_clock;
static_assert(Clock::is_steady, "W01 requires a monotonic wall clock");

bool quiet = false;
int planned = 0;
double step = 0.;
double expected_terminal_time = 0.;
Clock::time_point started;
double min_area_ratio = 1.;
double max_fixed_displacement = 0.;
double peak_depth = 0.;
int active_cycles = 0;

bool configure(int n, int cycle, double time, int domains, int threads,
               int has_manual_sensor) {
    std::ifstream config("w01_inference_timing.cfg");
    if (!config.is_open()) return false;
    std::string extra;
    if (!(config >> planned >> step) || (config >> extra)
        || planned < 1 || planned > 404001 || step != 5e-7
        || n != 339 || domains != 1 || threads != 1
        || cycle != 0 || time != 0. || has_manual_sensor)
        throw std::runtime_error("Invalid C64R1 inference timing protocol");
    for (const char* marker : {"force_probe_mode.on", "force_correct_mode.on",
                               "dt_diagnostics.on", "dtnoda_diagnostics.on",
                               "dump_total_force.on", "CONTACT_0001.ctl",
                               "pure_compute.on", "w01_history_stride.cfg",
                               "w01_native_applied.bin"})
        if (std::ifstream(marker).good())
            throw std::runtime_error(std::string("Unexpected timing input: ") + marker);
    for (int i = 0; i < planned; ++i) expected_terminal_time += step;
    quiet = true;
    return true;
}

void finish(int n, int cycle, double time, const double* x, const double* v) {
    const auto stopped = Clock::now();
    if (n != 339 || cycle != planned || !std::isfinite(time)
        || std::abs(time - expected_terminal_time) > 1e-13)
        throw std::runtime_error("W01 timed integration clock mismatch");
    const double seconds = std::chrono::duration<double>(stopped - started).count();
    std::ofstream terminal("w01_inference_terminal.f64", std::ios::binary);
    for (auto values : {x, v}) {
        for (int i = 0; i < 3 * n; ++i)
            if (!std::isfinite(values[i])) throw std::runtime_error("Nonfinite W01 terminal state");
        terminal.write(reinterpret_cast<const char*>(values), 3 * n * sizeof(double));
    }
    terminal.close();
    std::ofstream receipt("w01_inference_timing.json");
    receipt << std::setprecision(17)
            << "{\n  \"schema\": \"w01-c64r1-pure-native-inference-v1\","
            << "\n  \"integration_wall_s\": " << seconds
            << ",\n  \"completed_native_steps\": " << cycle
            << ",\n  \"terminal_time_s\": " << time
            << ",\n  \"native_dt_s\": " << step
            << ",\n  \"terminal_node_count\": " << n
            << ",\n  \"model_preloaded\": true"
            << ",\n  \"min_area_ratio\": " << min_area_ratio
            << ",\n  \"max_fixed_displacement_m\": " << max_fixed_displacement
            << ",\n  \"peak_penetration_m\": " << peak_depth
            << ",\n  \"contact_active_cycles\": " << active_cycles << "\n}\n";
    receipt.close();
    if (!terminal || !receipt) throw std::runtime_error("Cannot archive W01 terminal certificate");
}
}
