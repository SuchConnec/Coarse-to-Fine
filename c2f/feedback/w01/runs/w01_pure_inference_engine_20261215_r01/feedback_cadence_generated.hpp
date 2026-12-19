// Included inside the original native replay namespace, after Dof.
class Feedback {
    static constexpr int total_nodes = 403;
    static constexpr int moving_nodes = 193;
    static constexpr std::streamoff header_size = 32 + 24 * total_nodes;
    static constexpr std::streamoff frame_size = 68 + 48 * moving_nodes;

    int start_ = 0;
    int stop_ = 0;
    int next_ = 0;
    int pulse_cycle_ = 0;
    int pulse_id_ = 0;
    int pulse_axis_ = 0;
    double kp_ = 0.0;
    double kd_ = 0.0;
    double pulse_dv_ = 0.0;
    bool configured_ = false;
    std::ifstream target_;
    std::ofstream history_;
    std::vector<int> target_slots_;
    std::vector<double> held_force_;
    std::array<double, 6 * moving_nodes> frame_{};

public:
    void initialize(const std::vector<Dof>& dofs, const std::vector<int>& native_ids) {
        if (!exists("w01_feedback.cfg")) return;
        std::ifstream config("w01_feedback.cfg");
        std::string extra;
        require(bool(config >> start_ >> stop_ >> kp_ >> kd_ >> pulse_cycle_
                            >> pulse_id_ >> pulse_axis_ >> pulse_dv_)
                && !(config >> extra), "Invalid W01 feedback configuration");
        require(start_ >= 0 && start_ < stop_ && pulse_cycle_ >= start_ && pulse_cycle_ < stop_,
                "Invalid W01 feedback/pulse cycle range");
        require(std::isfinite(kp_) && kp_ >= 0.0 && std::isfinite(kd_) && kd_ >= 0.0
                && std::isfinite(pulse_dv_), "Invalid W01 feedback gains or pulse");
        const auto pulse = std::find_if(dofs.begin(), dofs.end(), [&](const Dof& dof) {
            return dof.ext == pulse_id_ && dof.axis == pulse_axis_ && dof.role == 1;
        });
        require(pulse != dofs.end(), "W01 pulse requires a free wheel coordinate");

        target_.open("w01_target_native.bin", std::ios::binary);
        const std::array<char, 8> expected{{'W','0','1','N','A','T','2',0}};
        std::array<char, 8> magic{};
        require(bool(target_.read(magic.data(), magic.size())) && magic == expected,
                "Invalid W01 feedback target magic");
        const auto total = read<std::int32_t>(target_);
        const auto moving = read<std::int32_t>(target_);
        const auto records = read<std::int64_t>(target_);
        const auto captures = read<std::int64_t>(target_);
        require(total == total_nodes && moving == moving_nodes && records > 1
                && captures == records - 1 && stop_ <= captures
                && records <= (std::numeric_limits<std::streamoff>::max() - header_size) / frame_size,
                "Invalid W01 feedback target lengths");
        std::set<int> seen;
        std::vector<int> moving_ids, moving_roles;
        for (int index = 0; index < total; ++index) {
            const int id = read<std::int32_t>(target_);
            const int role = read<std::int32_t>(target_);
            const double qx = read<double>(target_);
            const double qy = read<double>(target_);
            require(seen.insert(id).second
                    && std::find(native_ids.begin(), native_ids.end(), id) != native_ids.end()
                    && role >= 0 && role <= 3 && std::isfinite(qx) && std::isfinite(qy),
                    "Invalid W01 feedback target node record");
            if (role != 0) {
                moving_ids.push_back(id);
                moving_roles.push_back(role);
            }
        }
        require(moving_ids.size() == moving_nodes, "Invalid W01 feedback target moving-node count");
        for (const auto& dof : dofs) {
            const auto match = std::find(moving_ids.begin(), moving_ids.end(), dof.ext);
            require(match != moving_ids.end(), "W01 feedback DOF absent in target");
            const int slot = static_cast<int>(match - moving_ids.begin());
            require(moving_roles[slot] == dof.role, "W01 feedback target DOF role mismatch");
            target_slots_.push_back(slot);
        }
        target_.seekg(0, std::ios::end);
        require(target_.tellg() == header_size + frame_size * records,
                "Invalid W01 feedback target file size");
        target_.seekg(header_size + frame_size * start_, std::ios::beg);
        require(bool(target_), "Cannot seek W01 feedback target");

        require(!exists("w01_feedback_history.csv"), "Refusing to overwrite W01 feedback history");
        history_.open("w01_feedback_history.csv");
        history_ << "cycle,time_s,dt1_s,dt2_s,position_rms_m,velocity_rms_m_s,"
                    "feedback_rms_n,feedback_max_abs_n,pulse_applied_n\n"
                 << std::setprecision(17);
        require(bool(history_), "Cannot create W01 feedback history");
        held_force_.resize(dofs.size());
        next_ = start_;
        configured_ = true;
    }

    void adjust(int cycle, double time, double dt1, double dt2, const double* x,
                const double* v, const std::vector<Dof>& dofs, std::vector<double>& force,
                const CadenceAction& action) {
        if (!configured_ || cycle < start_ || cycle >= stop_) return;
        const auto target_cycle = read<std::int32_t>(target_);
        const auto target_time = read<double>(target_);
        const auto target_dt1 = read<double>(target_);
        const auto target_dt2 = read<double>(target_);
        require(cycle == next_ && target_cycle == cycle
                && std::abs(target_time - time) <= 1e-14
                && std::abs(target_dt1 - dt1) <= 1e-14
                && std::abs(target_dt2 - dt2) <= 1e-14, "W01 feedback target clock mismatch");
        target_.ignore(5 * sizeof(double));  // Reference angles and angular velocities.
        require(bool(target_.read(reinterpret_cast<char*>(frame_.data()),
                                  frame_.size() * sizeof(double))),
                "Truncated W01 feedback target frame");
        ++next_;

        double q_squared = 0.0;
        double v_squared = 0.0;
        double force_squared = 0.0;
        double max_force = 0.0;
        double pulse_force = 0.0;
        for (std::size_t index = 0; index < dofs.size(); ++index) {
            const auto& dof = dofs[index];
            if (dof.role != 1) continue;
            const int native_index = 3 * dof.n + dof.axis;
            const int target_index = 6 * target_slots_[index] + dof.axis;
            const double eq = x[native_index] - frame_[target_index];
            const double ev = v[native_index] - frame_[target_index + 2];
            if (action.update_feedback) {
                held_force_[index] = -dof.mass * (kp_ * eq + kd_ * ev);
            }
            const double feedback = action.feedback_multiplier * held_force_[index];
            require(std::isfinite(eq) && std::isfinite(ev) && std::isfinite(feedback),
                    "Nonfinite W01 feedback state or force");
            q_squared += eq * eq;
            v_squared += ev * ev;
            force_squared += feedback * feedback;
            max_force = std::max(max_force, std::abs(feedback));
            if (feedback != 0.0) force[index] += feedback;
            if (cycle == pulse_cycle_ && dof.ext == pulse_id_ && dof.axis == pulse_axis_) {
                pulse_force = dof.mass * pulse_dv_ / (0.5 * (dt1 + dt2));
                require(std::isfinite(pulse_force), "Nonfinite W01 pulse force");
                if (pulse_force != 0.0) force[index] += pulse_force;
            }
        }
        history_ << cycle << ',' << time << ',' << dt1 << ',' << dt2 << ','
                 << std::sqrt(q_squared / 128.0) << ','
                 << std::sqrt(v_squared / 128.0) << ','
                 << std::sqrt(force_squared / 128.0) << ','
                 << max_force << ',' << pulse_force << '\n';
        if ((cycle - start_) % 256 == 0) history_.flush();
        require(bool(history_), "Cannot append W01 feedback history");
    }
};
