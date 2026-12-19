// Included in the native replay namespace after Dof and the binary I/O helpers.
class RecoveryFeedback {
    static constexpr std::int32_t nodes = 403;
    static constexpr std::int32_t coordinates = 256;
    static constexpr int hold_steps = 2;
    static constexpr double clock_tolerance = 1e-12;
    static constexpr std::streamoff header_bytes = 24;
    static constexpr std::streamoff target_row_bytes = 4 + (1 + 2 * coordinates) * 8;

    int start_ = 0;
    int stop_ = 0;
    std::int64_t remaining_ = 0;
    double kp_ = 0.0;
    double kd_ = 0.0;
    std::array<std::size_t, coordinates> force_indices_{};
    std::array<double, coordinates> held_{};
    std::array<double, 2 * coordinates> reference_{};
    std::ifstream target_;
    std::ofstream applied_;

public:
    void initialize(const std::vector<Dof>& dofs, std::int64_t horizon, bool use_gp_feedback) {
        if (!exists("w01_recovery.cfg")) return;
        require(!use_gp_feedback, "W01 recovery and GP feedback cannot share a lane");
        std::ifstream config("w01_recovery.cfg");
        std::string extra;
        require(bool(config >> start_ >> stop_ >> kp_ >> kd_) && !(config >> extra)
                    && start_ >= 0 && start_ < stop_ && stop_ <= horizon
                    && start_ % hold_steps == 0 && stop_ % hold_steps == 0
                    && std::isfinite(kp_) && kp_ >= 0.0 && std::isfinite(kd_) && kd_ >= 0.0,
                "Invalid W01 recovery window or gains");

        std::size_t count = 0;
        for (std::size_t index = 0; index < dofs.size(); ++index) {
            if (dofs[index].role != 1) continue;
            require(count < force_indices_.size(), "Too many free W01 recovery coordinates");
            force_indices_[count++] = index;
        }
        require(count == force_indices_.size(), "Incomplete W01 recovery coordinate mask");

        target_.open("w01_recovery_target.bin", std::ios::binary);
        const std::array<char, 8> expected{{'W', '0', '1', 'R', 'C', 'T', '1', 0}};
        std::array<char, 8> magic{};
        require(bool(target_.read(magic.data(), magic.size())) && magic == expected,
                "Invalid W01 recovery target magic");
        const auto model_nodes = read<std::int32_t>(target_);
        const auto model_coordinates = read<std::int32_t>(target_);
        remaining_ = read<std::int64_t>(target_);
        require(model_nodes == nodes && model_coordinates == coordinates
                    && remaining_ == (stop_ - start_) / hold_steps,
                "Invalid W01 recovery target dimensions or window");
        target_.seekg(0, std::ios::end);
        require(target_.tellg() == header_bytes + remaining_ * target_row_bytes,
                "Invalid W01 recovery target file size");
        target_.seekg(header_bytes, std::ios::beg);
        require(bool(target_), "Cannot seek W01 recovery target");

        require(!exists("w01_recovery_applied.bin"), "Refusing to overwrite W01 recovery trace");
        applied_.open("w01_recovery_applied.bin", std::ios::binary);
        const char out_magic[8] = {'W', '0', '1', 'R', 'E', 'C', '1', 0};
        applied_.write(out_magic, sizeof(out_magic));
        write<std::int32_t>(applied_, nodes);
        write<std::int32_t>(applied_, coordinates);
        write<std::int64_t>(applied_, remaining_);
        require(bool(applied_), "Cannot create W01 recovery trace");
    }

    void adjust(int cycle, double time, const double* x, const double* v,
                const std::vector<Dof>& dofs, std::vector<double>& force) {
        if (cycle < start_ || cycle >= stop_) return;
        if (cycle % hold_steps == 0) {
            require(remaining_ > 0, "W01 recovery target exhausted");
            const auto target_cycle = read<std::int32_t>(target_);
            const auto target_time = read<double>(target_);
            require(target_cycle == cycle && std::abs(target_time - time) <= clock_tolerance,
                    "W01 recovery target phase differs from the engine phase");
            require(bool(target_.read(reinterpret_cast<char*>(reference_.data()),
                                      reference_.size() * sizeof(double))),
                    "Truncated W01 recovery target row");
            for (std::size_t index = 0; index < force_indices_.size(); ++index) {
                const auto& dof = dofs[force_indices_[index]];
                const int state_index = 3 * dof.n + dof.axis;
                const double q_error = x[state_index] - reference_[index];
                const double v_error = v[state_index] - reference_[coordinates + index];
                held_[index] = -dof.mass * (kp_ * q_error + kd_ * v_error);
                require(std::isfinite(held_[index]), "Nonfinite W01 recovery force");
            }
            write<std::int32_t>(applied_, cycle);
            write<double>(applied_, time);
            applied_.write(reinterpret_cast<const char*>(held_.data()), held_.size() * sizeof(double));
            if (--remaining_ == 0) {
                target_.close();
                applied_.flush();
            }
            require(bool(applied_), "Cannot append W01 recovery trace");
        }
        for (std::size_t index = 0; index < force_indices_.size(); ++index) {
            force[force_indices_[index]] += held_[index];
        }
    }
};
