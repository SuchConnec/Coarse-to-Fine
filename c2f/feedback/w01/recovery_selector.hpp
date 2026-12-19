// Included after Dof and the binary I/O helpers in the native replay namespace.
class RecoverySelector {
    static constexpr int pulse_node = 189;
    static constexpr int pulse_axis = 0;
    static constexpr int pulse_updates = 24;
    static constexpr int hold_steps = 2;
    static constexpr double update_s = 1e-6;
    static constexpr double velocity_deadband_m_s = 1e-10;
    static constexpr double pi = 3.14159265358979323846;
    static constexpr const char* config_path = "w01_recovery_selector.cfg";
    static constexpr const char* trace_path = "w01_recovery_selector.csv";

    int trigger_cycle_ = -1;
    std::size_t held_index_ = 0;
    int state_index_ = 0;
    double mass_ = 0.0;
    double coarse_baseline_ = 0.0;
    double gain_ = 0.0;
    double amplitude_limit_ = 0.0;
    double correction_dv_ = 0.0;
    bool sampled_ = false;

public:
    bool enabled() const { return trigger_cycle_ >= 0; }

    void initialize(std::int64_t start, std::int64_t stop, bool phase_only,
                    const std::vector<Dof>& dofs, const std::array<std::size_t, 256>& force_indices) {
        if (!exists(config_path)) return;
        std::ifstream config(config_path);
        std::string extra;
        require(bool(config >> trigger_cycle_ >> coarse_baseline_ >> gain_ >> amplitude_limit_)
                    && !(config >> extra) && phase_only && trigger_cycle_ >= start
                    && trigger_cycle_ <= stop - hold_steps * pulse_updates
                    && trigger_cycle_ % hold_steps == 0 && std::isfinite(coarse_baseline_)
                    && std::isfinite(gain_) && gain_ > 0.0
                    && std::isfinite(amplitude_limit_) && amplitude_limit_ > 0.0,
                "Invalid W01 recovery selector settings");
        require(!exists(trace_path), "Refusing to overwrite W01 recovery selector trace");

        for (std::size_t i = 0; i < force_indices.size(); ++i) {
            const auto& dof = dofs[force_indices[i]];
            if (dof.ext != pulse_node || dof.axis != pulse_axis) continue;
            held_index_ = i;
            state_index_ = 3 * dof.n + dof.axis;
            mass_ = dof.mass;
            return;
        }
        require(false, "W01 recovery selector node or axis not in the free force mask");
    }

    void add(int cycle, double time, const double* v, std::array<double, 256>& held) {
        if (!enabled() || cycle < trigger_cycle_ || cycle - trigger_cycle_ >= hold_steps * pulse_updates) {
            return;
        }
        require((cycle - trigger_cycle_) % hold_steps == 0, "W01 selector called off the force-update grid");
        const int update = (cycle - trigger_cycle_) / hold_steps;
        if (update == 0) {
            require(!sampled_, "W01 recovery selector sampled its trigger twice");
            const double coarse_velocity = v[state_index_];
            const double residual = coarse_velocity - coarse_baseline_;
            const double proposed = std::abs(residual) <= velocity_deadband_m_s ? 0.0 : -gain_ * residual;
            require(std::isfinite(proposed), "Nonfinite W01 recovery selector pulse");
            correction_dv_ = std::max(-amplitude_limit_, std::min(amplitude_limit_, proposed));
            sampled_ = true;
            std::ofstream trace(trace_path);
            trace << "cycle,time_s,node,axis,coarse_half_velocity_m_s,coarse_baseline_m_s,"
                     "residual_m_s,gain,dv_m_s,amplitude_limit_m_s\n"
                  << std::setprecision(17) << cycle << ',' << time << ',' << pulse_node << ',' << pulse_axis
                  << ',' << coarse_velocity << ',' << coarse_baseline_ << ',' << residual << ',' << gain_
                  << ',' << correction_dv_ << ',' << amplitude_limit_ << '\n';
            trace.close();
            require(bool(trace), "Cannot write W01 recovery selector trace");
        }
        require(sampled_, "W01 recovery selector did not observe its trigger");

        // Midpoint samples of sin squared sum to half the pulse update count.
        const double shape = std::sin(pi * (update + 0.5) / pulse_updates);
        const double pulse = mass_ * correction_dv_ * shape * shape / (update_s * pulse_updates / 2);
        held[held_index_] += pulse;
        require(std::isfinite(held[held_index_]), "Nonfinite W01 recovery selector force");
    }
};
