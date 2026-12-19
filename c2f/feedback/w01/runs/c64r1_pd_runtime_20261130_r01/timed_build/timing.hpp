// Timing-only counters for one pinned native process. The hook is single-threaded.
using Clock = std::chrono::steady_clock;
static_assert(Clock::is_steady, "The profiling clock must be monotonic");

std::int64_t elapsed_ns(Clock::time_point start, Clock::time_point stop) {
    return std::chrono::duration_cast<std::chrono::nanoseconds>(stop - start).count();
}

struct HookTiming {
    std::int64_t calls = 0, reference_rows = 0;
    std::int64_t hook_ns = 0, init_ns = 0, nominal_ns = 0, reference_ns = 0;
    std::int64_t pd_update_ns = 0, hold_add_ns = 0, apply_audit_ns = 0, trace_ns = 0;
    std::int64_t final_flush_ns = 0;

    void write_receipt() const {
        constexpr int pairs = 10000;
        std::int64_t pair_sum = 0;
        for (int i = 0; i < pairs; ++i) {
            const auto start = Clock::now();
            pair_sum += elapsed_ns(start, Clock::now());
        }
        std::ofstream out("w01_correct_timing.json");
        out << "{\n  \"schema\": \"w01-c64r1-correct-timing-v1\","
            << "\n  \"clock\": \"std::chrono::steady_clock, nanoseconds of wall time\","
            << "\n  \"calls\": " << calls
            << ",\n  \"reference_rows\": " << reference_rows
            << ",\n  \"correct_total_ns\": " << hook_ns
            << ",\n  \"initialize_ns\": " << init_ns
            << ",\n  \"nominal_force_ns\": " << nominal_ns
            << ",\n  \"reference_read_and_check_ns\": " << reference_ns
            << ",\n  \"pd_compute_and_check_ns\": " << pd_update_ns
            << ",\n  \"held_feedback_add_ns\": " << hold_add_ns
            << ",\n  \"force_application_and_mask_audit_ns\": " << apply_audit_ns
            << ",\n  \"force_trace_and_periodic_summary_ns\": " << trace_ns
            << ",\n  \"shutdown_summary_outside_hook_ns\": " << final_flush_ns
            << ",\n  \"empty_clock_pair_mean_ns\": " << double(pair_sum)/pairs
            << ",\n  \"empty_clock_pairs\": " << pairs << "\n}\n";
    }
};
HookTiming timing;
