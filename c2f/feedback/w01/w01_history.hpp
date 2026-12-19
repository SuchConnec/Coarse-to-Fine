// Optional W01 output cadence. Contact checks and force integration remain native-step operations.
#include <algorithm>
#include <cmath>
#include <fstream>
#include <iomanip>
#include <stdexcept>
#include <string>

namespace w01_history {
int stride = 0;

struct ContactHistory {
    std::ofstream events;
    int cycles = 0, stored = 0, active_cycles = 0, episodes = 0;
    int first_active = -1, last_active = -1, peak_depth_cycle = -1;
    bool in_contact = false;
    double peak_depth = 0, peak_vertical_force = 0;
    double min_area_ratio = 1, max_fixed_displacement = 0, cumulative_correction_work = 0;
    double last_time = 0, last_fx = 0, last_fy = 0, impulse_x = 0, impulse_y = 0;

    void configure() {
        std::ifstream config("w01_history_stride.cfg");
        if (!config.is_open()) return;
        std::string extra;
        if (!(config >> stride) || stride < 1 || (config >> extra))
            throw std::runtime_error("Invalid W01 history stride");
        events.open("w01_contact_events.csv");
        events << "cycle,time_s,in_contact\n" << std::setprecision(17);
        if (!events) throw std::runtime_error("Cannot open W01 contact events");
    }

    void observe(int cycle, double time, int active, double depth, double fx, double fy) {
        if (cycle != cycles || (cycles && time <= last_time))
            throw std::runtime_error("W01 contact observation clock lost a step");
        if (cycles) {
            impulse_x += (time - last_time) * (last_fx + fx) * 0.5;
            impulse_y += (time - last_time) * (last_fy + fy) * 0.5;
        }
        last_time = time;
        last_fx = fx;
        last_fy = fy;
        ++cycles;
        if (cycle % stride == 0) ++stored;
        if (active > 0) {
            ++active_cycles;
            if (first_active < 0) first_active = cycle;
            last_active = cycle;
        }
        if ((active > 0) != in_contact) {
            in_contact = active > 0;
            if (in_contact) ++episodes;
            events << cycle << ',' << time << ',' << int(in_contact) << '\n';
        }
        if (depth > peak_depth || peak_depth_cycle < 0) {
            peak_depth = depth;
            peak_depth_cycle = cycle;
        }
        peak_vertical_force = std::max(peak_vertical_force, std::abs(fy));
    }

    ~ContactHistory() {
        if (!cycles || !stride) return;
        std::ofstream receipt("w01_history_summary.json");
        receipt << std::setprecision(17)
                << "{\n  \"native_cycles\": " << cycles << ",\n  \"history_stride\": " << stride
                << ",\n  \"history_rows\": " << stored << ",\n  \"active_cycles\": " << active_cycles
                << ",\n  \"contact_episodes\": " << episodes << ",\n  \"first_active_cycle\": " << first_active
                << ",\n  \"last_active_cycle\": " << last_active << ",\n  \"last_time_s\": " << last_time
                << ",\n  \"peak_penetration_m\": " << peak_depth
                << ",\n  \"peak_penetration_cycle\": " << peak_depth_cycle
                << ",\n  \"peak_abs_vertical_slave_force_n\": " << peak_vertical_force
                << ",\n  \"min_area_ratio\": " << min_area_ratio
                << ",\n  \"max_fixed_displacement_m\": " << max_fixed_displacement
                << ",\n  \"cumulative_correction_work_j\": " << cumulative_correction_work
                << ",\n  \"contact_impulse_trapezoid_xy_ns\": [" << impulse_x << ", " << impulse_y << "]\n}\n";
    }
} contact;

bool due(int cycle) { return stride == 0 || cycle % stride == 0; }
}
