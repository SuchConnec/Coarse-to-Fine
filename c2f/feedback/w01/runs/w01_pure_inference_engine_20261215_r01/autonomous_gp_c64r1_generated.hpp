// Included within the W01 native replay namespace after Dof and CadenceAction.
class NominalGp {
    static constexpr int components = 129;
    static constexpr int steps_per_bin = 4;
    static constexpr double step_s = 5e-7;

    struct Section {
        std::int64_t begin, end, first_center, stride, centers;
        std::vector<double> coefficients;
    };

    std::vector<Section> sections_;
    std::size_t section_index_ = 0;
    std::int64_t latest_bin_ = -1;
    std::array<double, components> previous_{}, latest_{};
    double interval_s_ = 0;
    double expected_time_ = 0;
    int cells_ = 0;
    int pulse_cycle_ = 0;
    std::size_t pulse_index_ = 0;
    double pulse_dv_ = 0;

    void forecast(std::int64_t bin) {
        require(bin == latest_bin_ + 1, "W01 nominal GP bin clock skipped a bin");
        while (section_index_ + 1 < sections_.size() && bin >= sections_[section_index_].end) {
            ++section_index_;
        }
        const auto& section = sections_[section_index_];
        require(bin >= section.begin && bin < section.end, "W01 nominal GP ran outside its horizon");

        previous_.swap(latest_);
        latest_.fill(0.0);
        const auto middle = (bin - section.first_center) / section.stride;
        const auto radius = 4 * section.stride;
        const auto first = std::max<std::int64_t>(0, middle - 4);
        const auto stop = std::min(section.centers, middle + 5);
        for (auto center = first; center < stop; ++center) {
            const auto distance = std::abs(bin - (section.first_center + center * section.stride));
            if (distance >= radius) continue;
            const double r = static_cast<double>(distance) / radius;
            const double gap = 1.0 - r;
            const double gap2 = gap * gap;
            const double weight = (gap2 * gap2) * (1.0 + 4.0 * r);
            const auto* alpha = section.coefficients.data() + center * components;
            for (int i = 0; i < components; ++i) latest_[i] += weight * alpha[i];
        }
        latest_bin_ = bin;
    }

public:
    int initialize(std::istream& model, std::int64_t bins, const std::vector<Dof>& dofs,
                   bool use_feedback) {
        interval_s_ = read<double>(model);
        const auto section_count = read<std::int64_t>(model);
        require(bins > 0 && bins <= 101001 && interval_s_ == steps_per_bin * step_s
                    && section_count > 0 && section_count <= bins && dofs.size() == components,
                "Invalid W01 nominal GP interval or dimensions");

        std::int64_t start = 0;
        std::int64_t total_centers = 0;
        for (std::int64_t i = 0; i < section_count; ++i) {
            Section section{};
            section.begin = read<std::int64_t>(model);
            section.end = read<std::int64_t>(model);
            section.first_center = read<std::int64_t>(model);
            section.stride = read<std::int64_t>(model);
            section.centers = read<std::int64_t>(model);
            require(section.begin == start && section.end > start && section.end <= bins
                        && section.first_center >= 0 && section.first_center < bins
                        && section.stride > 0 && section.stride <= bins
                        && section.centers > 0 && section.centers <= bins,
                    "Invalid W01 nominal GP section metadata");
            const auto last_center = section.first_center + (section.centers - 1) * section.stride;
            const auto radius = 4 * section.stride;
            total_centers += section.centers;
            require(last_center < bins && section.first_center - radius < section.begin
                        && last_center + radius >= section.end && total_centers <= 10 * bins,
                    "W01 nominal GP section does not cover its bins or has too many centers");
            section.coefficients.resize(static_cast<std::size_t>(section.centers) * components);
            const auto bytes = static_cast<std::streamsize>(section.coefficients.size() * sizeof(double));
            require(bool(model.read(reinterpret_cast<char*>(section.coefficients.data()), bytes))
                        && std::all_of(section.coefficients.begin(), section.coefficients.end(),
                                       [](double value) { return std::isfinite(value); }),
                    "Invalid W01 nominal GP coefficients");
            start = section.end;
            sections_.push_back(std::move(section));
        }
        require(start == bins && model.peek() == std::char_traits<char>::eof(),
                "W01 nominal GP extent does not match the model file");

        std::ifstream cadence("w01_force_cadence.cfg");
        int hold_steps = 0;
        std::string mode, extra;
        require(bool(cadence >> mode >> hold_steps >> cells_) && !(cadence >> extra)
                    && mode == "hold" && hold_steps == 2 && cells_ > 0
                    && cells_ <= steps_per_bin * bins,
                "W01 autonomous GP requires hold 2 and a model covering the horizon");

        // The feedback model applies the optional pulse itself. The nominal-only lane
        // reads the same pulse settings so both lanes receive the same impulse.
        if (!use_feedback && exists("w01_feedback.cfg")) {
            std::ifstream config("w01_feedback.cfg");
            int first = 0, last = 0, pulse_id = 0, pulse_axis = 0;
            double kp = 0, kd = 0;
            require(bool(config >> first >> last >> kp >> kd >> pulse_cycle_ >> pulse_id
                                >> pulse_axis >> pulse_dv_) && !(config >> extra)
                        && first == 0 && last == cells_ && kp == 0 && kd == 0
                        && pulse_cycle_ >= 0 && pulse_cycle_ < cells_ && std::isfinite(pulse_dv_),
                    "Invalid W01 nominal-only GP pulse configuration");
            const auto dof = std::find_if(dofs.begin(), dofs.end(), [=](const Dof& d) {
                return d.role == 1 && d.ext == pulse_id && d.axis == pulse_axis;
            });
            require(dof != dofs.end(), "W01 nominal-only GP pulse requires a free wheel coordinate");
            pulse_index_ = static_cast<std::size_t>(dof - dofs.begin());
        }
        return cells_;
    }

    double apply(int cycle, double time, double dt1, double dt2,
                 const std::vector<Dof>& dofs, std::vector<double>& force) {
        const auto clock = std::max({std::abs(time - expected_time_),
            std::abs(dt1 - (cycle == 0 ? 0.0 : step_s)), std::abs(dt2 - step_s)});
        require(cycle >= 0 && cycle < cells_ && std::isfinite(time) && std::isfinite(dt1)
                    && std::isfinite(dt2) && clock <= 1e-14,
                "W01 autonomous GP native clock mismatch");
        const auto bin = cycle / steps_per_bin;
        if (bin != latest_bin_) forecast(bin);
        if (cycle > 0 && cycle % steps_per_bin == 0) {
            // A velocity cell centered on a bin edge uses both adjacent predictions.
            // Take the physical overlap on the same clock used in table-label retiming.
            const double left = time - dt1 / 2.0;
            const double width = (dt1 + dt2) / 2.0;
            const double fraction = (bin * interval_s_ - left) / width;
            require(fraction > 0 && fraction < 1, "Invalid W01 autonomous GP cell overlap");
            for (int i = 0; i < components; ++i) {
                force[i] = fraction * previous_[i] + (1.0 - fraction) * latest_[i];
            }
        } else {
            std::copy(latest_.begin(), latest_.end(), force.begin());
        }
        if (cycle == pulse_cycle_ && pulse_dv_ != 0.0) {
            force[pulse_index_] += dofs[pulse_index_].mass * pulse_dv_ / ((dt1 + dt2) / 2.0);
        }
        expected_time_ += step_s;
        return clock;
    }
};
