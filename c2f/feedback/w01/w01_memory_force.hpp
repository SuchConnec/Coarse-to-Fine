// Included after Dof and the binary helpers inside the native replay namespace.
class W01MemoryForce {
    static constexpr int wheel_count = 256;
    static constexpr int raw_count = 2 * wheel_count;
    static constexpr const char* model_path = "w01_memory_force.bin";

    int features_ = 0, memories_ = 0, mode_ = 0;
    int updates_ = 0, evaluations_ = 0, applied_cycles_ = 0, completed_bins_ = 0;
    std::array<std::size_t, wheel_count> force_indices_{};
    std::array<int, wheel_count> state_indices_{};
    std::array<double, wheel_count> q0_{}, bias_{}, amplitude_{}, signed_force_{}, bin_impulse_{};
    std::array<double, raw_count> raw_{};
    std::vector<double> decay_, input_, output_, state_;
    double max_initial_delta_ = 0.0, max_force_ = 0.0, max_history_force_ = 0.0;
    double max_bin_impulse_ = 0.0;

    template<class T> static void read_array(std::istream& stream, T& values) {
        const auto bytes = static_cast<std::streamsize>(values.size() * sizeof(double));
        require(bool(stream.read(reinterpret_cast<char*>(values.data()), bytes))
                    && std::all_of(values.begin(), values.end(), [](double x) { return std::isfinite(x); }),
                "Invalid W01 memory-force coefficients");
    }

    static double max_abs(const std::array<double, wheel_count>& values) {
        double maximum = 0.0;
        for (double x : values) maximum = std::max(maximum, std::abs(x));
        return maximum;
    }

    void sample(const double* x, const double* v) {
        for (int j = 0; j < wheel_count; ++j) {
            const int k = state_indices_[j];
            raw_[j] = x[k] - q0_[j];
            raw_[j + wheel_count] = v[k];
            require(std::isfinite(raw_[j]) && std::isfinite(raw_[j + wheel_count]),
                    "Nonfinite W01 memory-force inputs");
        }
        if (updates_ == 0) {
            for (int j = 0; j < wheel_count; ++j) {
                max_initial_delta_ = std::max(max_initial_delta_, std::abs(raw_[j]));
            }
        }
        for (int i = 0; i < features_; ++i) {
            const auto* row = input_.data() + i * raw_count;
            double value = 0.0;
            for (int j = 0; j < raw_count; ++j) value += row[j] * raw_[j];
            require(std::isfinite(value), "Nonfinite W01 memory-force reduced state");
            state_[i] = value;
        }
    }

    void predict() {
        const auto width = state_.size();
        for (int i = 0; i < wheel_count; ++i) {
            const auto* row = output_.data() + i * width;
            double current = bias_[i], history = 0.0;
            for (int j = 0; j < features_; ++j) current += row[j] * state_[j];
            for (std::size_t j = features_; j < width; ++j) history += row[j] * state_[j];
            amplitude_[i] = current + history;
            require(std::isfinite(amplitude_[i]), "Nonfinite W01 memory-force prediction");
            max_history_force_ = std::max(max_history_force_, std::abs(history));
        }
        ++evaluations_;
    }

    void remember() {
        for (int k = 0; k < memories_; ++k) {
            auto* z = state_.data() + (k + 1) * features_;
            for (int j = 0; j < features_; ++j) {
                z[j] = decay_[k] * z[j] + (1.0 - decay_[k]) * state_[j];
                require(std::isfinite(z[j]), "Nonfinite W01 memory-force history");
            }
        }
        ++updates_;
    }

public:
    bool enabled() const { return features_ > 0; }

    void initialize(const std::vector<Dof>& dofs) {
        std::ifstream model(model_path, std::ios::binary);
        std::array<char, 8> magic{};
        const std::array<char, 8> expected{{'W', '0', '1', 'M', 'E', 'M', '1', 0}};
        require(bool(model.read(magic.data(), magic.size())) && magic == expected,
                "Invalid W01 memory-force magic");
        const auto coordinates = read<std::int32_t>(model);
        features_ = read<std::int32_t>(model);
        memories_ = read<std::int32_t>(model);
        mode_ = read<std::int32_t>(model);
        require(coordinates == wheel_count && features_ > 0 && features_ <= raw_count
                    && memories_ >= 0 && memories_ <= 64 && (mode_ == 0 || mode_ == 1),
                "Invalid W01 memory-force dimensions or mode");
        int free = 0;
        for (std::size_t j = 0; j < dofs.size(); ++j) {
            const auto& d = dofs[j];
            if (d.role != 1) continue;
            require(free < wheel_count, "Too many W01 wheel coordinates for memory force");
            force_indices_[free] = j;
            state_indices_[free++] = 3 * d.n + d.axis;
        }
        require(free == wheel_count, "W01 memory-force coordinate mask mismatch");

        decay_.resize(memories_);
        input_.resize(features_ * raw_count);
        state_.resize(features_ * (1 + memories_));
        output_.resize(wheel_count * state_.size());
        read_array(model, q0_);
        read_array(model, decay_);
        require(std::all_of(decay_.begin(), decay_.end(), [](double x) { return x >= 0.0 && x < 1.0; }),
                "Invalid W01 memory-force time decay");
        read_array(model, input_);
        read_array(model, bias_);
        read_array(model, output_);
        require(model.peek() == std::char_traits<char>::eof(), "Trailing data in W01 memory-force model");
    }

    void adjust(int cycle, double dt1, double dt2, const double* x, const double* v,
                std::vector<double>& force) {
        if (!enabled()) return;
        require(cycle == applied_cycles_, "W01 memory-force cycle sequence mismatch");
        const auto previous = signed_force_;
        const bool boundary = cycle % 2 == 0;
        const double left = dt1 / 2.0, right = dt2 / 2.0;
        if (boundary) {
            for (int i = 0; i < wheel_count; ++i) bin_impulse_[i] += left * previous[i];
            if (cycle > 0 && cycle % 4 == 0) {
                max_bin_impulse_ = std::max(max_bin_impulse_, max_abs(bin_impulse_));
                bin_impulse_.fill(0.0);
                ++completed_bins_;
            }
            sample(x, v);
            if (mode_ == 0 || cycle % 4 == 0) predict();
            const double sign = mode_ == 1 && cycle % 4 == 2 ? -1.0 : 1.0;
            for (int i = 0; i < wheel_count; ++i) signed_force_[i] = sign * amplitude_[i];
            remember();
        }
        for (int i = 0; i < wheel_count; ++i) {
            const double impulse = (boundary ? right : left + right) * signed_force_[i];
            bin_impulse_[i] += impulse;
            const double correction = boundary ? (left * previous[i] + impulse) / (left + right) : signed_force_[i];
            force[force_indices_[i]] += correction;
            max_force_ = std::max(max_force_, std::abs(correction));
        }
        ++applied_cycles_;
    }

    void write_audit(std::ostream& out) const {
        out << ",\n  \"memory_force_enabled\": " << (enabled() ? "true" : "false")
            << ",\n  \"memory_force_mode\": " << mode_
            << ",\n  \"memory_force_feature_count\": " << features_
            << ",\n  \"memory_force_time_constant_count\": " << memories_
            << ",\n  \"memory_force_updates\": " << updates_
            << ",\n  \"memory_force_evaluations\": " << evaluations_
            << ",\n  \"memory_force_applied_cycles\": " << applied_cycles_
            << ",\n  \"memory_force_max_initial_position_delta_m\": " << max_initial_delta_
            << ",\n  \"memory_force_max_abs_n\": " << max_force_
            << ",\n  \"memory_force_max_abs_history_n\": " << max_history_force_
            << ",\n  \"memory_force_completed_2us_bins\": " << completed_bins_
            << ",\n  \"memory_force_max_completed_2us_bin_abs_impulse_ns\": " << max_bin_impulse_
            << ",\n  \"memory_force_pending_2us_bin_max_abs_impulse_ns\": " << max_abs(bin_impulse_);
    }
};
