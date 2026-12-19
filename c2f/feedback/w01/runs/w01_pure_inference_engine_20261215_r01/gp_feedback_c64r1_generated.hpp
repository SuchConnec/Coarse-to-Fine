// Included inside the W01 native replay namespace after Dof and CadenceAction.
class GpFeedback {
    static constexpr std::size_t coordinates = 128;
    static constexpr double clock_tolerance = 1e-12;

    std::ifstream model_;
    std::vector<double> staged_rows_;
    std::size_t staged_offset_ = 0;
    std::int64_t remaining_ = 0;
    double update_s_ = 0.0;
    double beta_q_ = 0.0;
    double beta_v_ = 0.0;
    int stop_ = 0;
    int pulse_cycle_ = 0;
    int pulse_index_ = -1;
    double pulse_dv_ = 0.0;
    std::array<std::size_t, coordinates> force_indices_{};
    std::array<int, coordinates> state_indices_{};
    std::array<double, coordinates> held_{};
    std::array<double, 3 * coordinates> row_{};

public:
    void initialize(const std::vector<Dof>& dofs, bool preload) {
        model_.open("w01_gp_model.bin", std::ios::binary);
        const std::array<char, 8> expected{{'W', '0', '1', 'G', 'P', 'A', '1', 0}};
        std::array<char, 8> magic{};
        require(bool(model_.read(magic.data(), magic.size())) && magic == expected,
                "Invalid W01 GP model magic");
        const auto total_nodes = read<std::int32_t>(model_);
        const auto model_coordinates = read<std::int32_t>(model_);
        remaining_ = read<std::int64_t>(model_);
        update_s_ = read<double>(model_);
        beta_q_ = read<double>(model_);
        beta_v_ = read<double>(model_);
        require(total_nodes == 339 && model_coordinates == coordinates
                    && remaining_ > 0 && remaining_ <= 202001
                    && std::isfinite(update_s_) && std::abs(update_s_ - 1e-6) <= clock_tolerance
                    && std::isfinite(beta_q_) && std::isfinite(beta_v_),
                "Invalid W01 GP model dimensions, clock or coefficients");
        constexpr std::streamoff header_bytes = 48;
        constexpr std::streamoff row_bytes = (1 + 3 * coordinates) * sizeof(double);
        model_.seekg(0, std::ios::end);
        require(model_.tellg() == header_bytes + remaining_ * row_bytes,
                "Invalid W01 GP model file size");
        model_.seekg(header_bytes, std::ios::beg);
        if (preload) {
            staged_rows_.resize(static_cast<std::size_t>(remaining_) * (1 + row_.size()));
            require(bool(model_.read(reinterpret_cast<char*>(staged_rows_.data()), remaining_ * row_bytes)),
                    "Truncated W01 GP model during preload");
            model_.close();
        }

        std::ifstream config("w01_feedback.cfg");
        std::string extra;
        int start, pulse_id, pulse_axis;
        double kp, kd;
        require(bool(config >> start >> stop_ >> kp >> kd >> pulse_cycle_
                            >> pulse_id >> pulse_axis >> pulse_dv_) && !(config >> extra)
                    && start == 0 && stop_ > 0 && (stop_ + 1LL) / 2 <= remaining_
                    && kp == 0.0 && kd == 0.0
                    && pulse_cycle_ >= start && pulse_cycle_ < stop_ && std::isfinite(pulse_dv_),
                "Invalid W01 GP feedback horizon, gains or pulse configuration");
        std::size_t count = 0;
        for (std::size_t index = 0; index < dofs.size(); ++index) {
            const auto& dof = dofs[index];
            if (dof.role != 1) continue;
            require(count < coordinates, "Too many free wheel DOFs for W01 GP feedback");
            force_indices_[count] = index;
            state_indices_[count] = 3 * dof.n + dof.axis;
            if (dof.ext == pulse_id && dof.axis == pulse_axis) pulse_index_ = int(index);
            ++count;
        }
        require(count == coordinates && pulse_index_ >= 0, "W01 GP DOF mask or pulse mismatch");
    }

    void adjust(int cycle, double time, double dt1, double dt2, const double* x,
                const double* v, const std::vector<Dof>& dofs, std::vector<double>& force,
                const CadenceAction& action) {
        require(cycle >= 0 && cycle < stop_ && action.feedback_multiplier == 1.0
                    && action.update_feedback == (cycle % 2 == 0)
                    && std::abs(2.0 * dt2 - update_s_) <= clock_tolerance,
                "W01 GP requires 0.5 us integration and feedback held for two steps");
        if (action.update_feedback) {
            require(remaining_ > 0, "W01 GP model exhausted before requested end");
            double model_time;
            if (staged_rows_.empty()) {
                model_time = read<double>(model_);
                require(bool(model_.read(reinterpret_cast<char*>(row_.data()), row_.size() * sizeof(double))),
                        "Truncated W01 GP model row");
            } else {
                model_time = staged_rows_[staged_offset_++];
                std::copy_n(staged_rows_.data() + staged_offset_, row_.size(), row_.data());
                staged_offset_ += row_.size();
            }
            require(std::abs(model_time - time) <= clock_tolerance,
                    "W01 GP model phase differs from the current engine phase");
            --remaining_;
            for (std::size_t i = 0; i < coordinates; ++i) {
                const int native = state_indices_[i];
                const double acceleration = row_[2 * coordinates + i]
                    + beta_q_ * (x[native] - row_[i]) + beta_v_ * (v[native] - row_[coordinates + i]);
                held_[i] = dofs[force_indices_[i]].mass * acceleration;
                require(std::isfinite(held_[i]), "Nonfinite W01 GP prediction");
            }
        }
        for (std::size_t i = 0; i < coordinates; ++i) force[force_indices_[i]] += held_[i];
        if (cycle == pulse_cycle_ && pulse_dv_ != 0.0) {
            const double pulse = dofs[pulse_index_].mass * pulse_dv_ / (0.5 * (dt1 + dt2));
            require(std::isfinite(pulse), "Nonfinite W01 GP pulse force");
            force[pulse_index_] += pulse;
        }
    }
};
