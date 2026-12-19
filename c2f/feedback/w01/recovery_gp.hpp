// Included in the native replay namespace after Dof and the binary I/O helpers.
class CoarseStateRecoveryGp {
    static constexpr std::int32_t nodes = 403;
    static constexpr std::int32_t coordinates = 256;
    static constexpr int hold_steps = 2;
    static constexpr double clock_tolerance = 1e-12;
    static constexpr std::streamoff header_bytes = 48;
    static constexpr std::streamoff model_row_bytes = 4 + (1 + coordinates) * 8;

    std::int64_t start_ = 0;
    std::int64_t stop_ = 0;
    std::int64_t next_update_ = 0;
    double beta_q_ = 0.0;
    double beta_v_ = 0.0;
    std::array<std::size_t, coordinates> force_indices_{};
    std::array<double, coordinates> held_{};
    std::array<double, coordinates> intercept_{};
    std::ifstream model_;
    std::ofstream applied_;

public:
    bool enabled() const { return stop_ > start_; }

    void initialize(const std::vector<Dof>& dofs, std::int64_t horizon) {
        model_.open("w01_recovery_gp.bin", std::ios::binary);
        const std::array<char, 8> expected{{'W', '0', '1', 'R', 'G', 'P', '1', 0}};
        std::array<char, 8> magic{};
        require(bool(model_.read(magic.data(), magic.size())) && magic == expected,
                "Invalid W01 coarse-state recovery model magic");
        const auto model_nodes = read<std::int32_t>(model_);
        const auto model_coordinates = read<std::int32_t>(model_);
        start_ = read<std::int64_t>(model_);
        stop_ = read<std::int64_t>(model_);
        beta_q_ = read<double>(model_);
        beta_v_ = read<double>(model_);
        require(model_nodes == nodes && model_coordinates == coordinates
                    && start_ >= 0 && start_ < stop_ && stop_ <= horizon
                    && start_ % hold_steps == 0 && stop_ % hold_steps == 0
                    && std::isfinite(beta_q_) && std::isfinite(beta_v_),
                "Invalid W01 coarse-state recovery model dimensions, window or gains");
        const auto rows = (stop_ - start_) / hold_steps;
        model_.seekg(0, std::ios::end);
        require(model_.tellg() == header_bytes + rows * model_row_bytes,
                "Invalid W01 coarse-state recovery model file size");
        model_.seekg(header_bytes, std::ios::beg);
        require(bool(model_), "Cannot seek W01 coarse-state recovery model");
        next_update_ = start_;

        std::size_t count = 0;
        for (std::size_t index = 0; index < dofs.size(); ++index) {
            if (dofs[index].role != 1) continue;
            require(count < force_indices_.size(), "Too many free W01 recovery coordinates");
            force_indices_[count++] = index;
        }
        require(count == force_indices_.size(), "Incomplete W01 recovery coordinate mask");

        require(!exists("w01_recovery_applied.bin"), "Refusing to overwrite W01 recovery trace");
        applied_.open("w01_recovery_applied.bin", std::ios::binary);
        const char out_magic[8] = {'W', '0', '1', 'R', 'E', 'C', '1', 0};
        applied_.write(out_magic, sizeof(out_magic));
        write<std::int32_t>(applied_, nodes);
        write<std::int32_t>(applied_, coordinates);
        write<std::int64_t>(applied_, rows);
        require(bool(applied_), "Cannot create W01 recovery trace");
    }

    void adjust(int cycle, double time, const double* x, const double* v,
                const std::vector<Dof>& dofs, std::vector<double>& force) {
        if (cycle < start_ || cycle >= stop_) return;
        if (cycle % hold_steps == 0) {
            const auto model_cycle = read<std::int32_t>(model_);
            const auto model_time = read<double>(model_);
            require(cycle == next_update_ && model_cycle == cycle
                        && std::abs(model_time - time) <= clock_tolerance,
                    "W01 coarse-state recovery model phase differs from the engine phase");
            require(bool(model_.read(reinterpret_cast<char*>(intercept_.data()),
                                     intercept_.size() * sizeof(double))),
                    "Truncated W01 coarse-state recovery model row");
            for (std::size_t index = 0; index < force_indices_.size(); ++index) {
                const auto& dof = dofs[force_indices_[index]];
                const int state_index = 3 * dof.n + dof.axis;
                const double acceleration =
                    intercept_[index] + beta_q_ * x[state_index] + beta_v_ * v[state_index];
                held_[index] = dof.mass * acceleration;
                require(std::isfinite(held_[index]), "Nonfinite W01 coarse-state recovery force");
            }
            write<std::int32_t>(applied_, cycle);
            write<double>(applied_, time);
            applied_.write(reinterpret_cast<const char*>(held_.data()), held_.size() * sizeof(double));
            next_update_ += hold_steps;
            if (next_update_ == stop_) {
                model_.close();
                applied_.flush();
            }
            require(bool(applied_), "Cannot append W01 recovery trace");
        }
        for (std::size_t index = 0; index < force_indices_.size(); ++index) {
            force[force_indices_[index]] += held_[index];
        }
    }
};
