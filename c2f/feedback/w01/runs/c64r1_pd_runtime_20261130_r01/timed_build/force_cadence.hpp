// Included inside the original native replay namespace.
struct CadenceAction {
    bool update_feedback;
    double feedback_multiplier;
};

class ForceCadence {
    int interval_ = 1;
    int cells_ = 0;
    bool pulse_ = false;
    std::vector<double> next_force_;

public:
    void initialize(std::size_t components, std::int64_t table_cells) {
        std::ifstream file("w01_force_cadence.cfg");
        std::string mode, extra;
        require(bool(file >> mode >> interval_ >> cells_) && !(file >> extra)
                    && (mode == "hold" || mode == "pulse")
                    && 1 <= interval_ && 1 <= cells_ && cells_ <= table_cells,
                "Invalid W01 force cadence");
        pulse_ = mode == "pulse";
        if (pulse_) next_force_.resize(components);
    }

    CadenceAction adjust(std::ifstream& input, int cycle, double time, double dt1, double dt2,
                         std::vector<double>& force) {
        require(cycle >= 0 && cycle < cells_, "W01 force cadence exceeded the declared horizon");
        const bool first = cycle % interval_ == 0;
        if (!pulse_) return {first, 1.0};
        if (!first) {
            std::fill(force.begin(), force.end(), 0.0);
            return {false, 0.0};
        }

        // Sum the nominal impulses for this block, including the initial half cell.
        const auto resume = input.tellg();
        const double width = (dt1 + dt2) / 2.0;
        const int length = std::min(interval_, cells_ - cycle);
        double multiplier = 1.0;
        for (int offset = 1; offset < length; ++offset) {
            const auto next_cycle = read<std::int32_t>(input);
            const double next_time = read<double>(input);
            const double next_dt1 = read<double>(input);
            const double next_dt2 = read<double>(input);
            require(next_cycle == cycle + offset && std::abs(next_time - (time + offset * dt2)) <= 1e-12
                        && next_dt1 == dt2 && next_dt2 == dt2,
                    "W01 force cadence requires consecutive fixed-step force records");
            require(bool(input.read(reinterpret_cast<char*>(next_force_.data()),
                                    next_force_.size() * sizeof(double))),
                    "Truncated W01 force cadence lookahead");
            const double factor = ((next_dt1 + next_dt2) / 2.0) / width;
            multiplier += factor;
            for (std::size_t i = 0; i < force.size(); ++i) force[i] += factor * next_force_[i];
        }
        input.seekg(resume);
        require(bool(input), "Cannot resume W01 native force read after cadence lookahead");
        return {true, multiplier};
    }
};
