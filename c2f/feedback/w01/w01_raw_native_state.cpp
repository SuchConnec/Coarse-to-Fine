// W01-only recording wrapper around the frozen, unmodified panel observer object.
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <string>

extern "C" void w01_panel_step_(int*,int*,double*,double*,double*,double*,double*,double*,int*,int*,int*);
extern "C" void w01_panel_correct_(int*,int*,double*,double*,double*,double*,double*,double*,double*,double*);

namespace {
constexpr int axes = 129;
constexpr double native_step = 2.5e-7;
constexpr char file_name[] = "w01_raw_c64r1_state.bin";
std::array<int, axes> slots{};
std::ofstream output;
std::int64_t previous_cycle = -1;
bool initialized = false;
struct StateRow {
    std::int64_t cycle;
    double time;
    std::array<double, axes> q, vminus;
};
static_assert(sizeof(StateRow) == 16 + 16 * axes, "Unexpected native state record alignment");
std::array<StateRow, 1024> rows;
std::size_t buffered = 0;

[[noreturn]] void fail(const char* message) {
    std::fprintf(stderr, "W01 raw native observer: %s\n", message);
    std::fflush(stderr);
    std::_Exit(86);
}

template<typename T> void put(const T& value) {
    output.write(reinterpret_cast<const char*>(&value), sizeof(value));
}

void flush_rows() {
    if (buffered) output.write(reinterpret_cast<const char*>(rows.data()), buffered * sizeof(StateRow));
    output.flush();
    if (!output) fail("native state write failed");
    buffered = 0;
}

void open_state(int count, const int* ids, const double* x) {
    // This dedicated engine intentionally requires a validated case-specific recording configuration.
    std::ifstream config("w01_raw_c64r1_state.cfg");
    std::string version;
    int nodes, width;
    double dt;
    if (!(config >> version >> nodes >> width >> dt) || version != "W01_RAW_C64R1_STATE_V1" ||
        count != 339 || nodes != count || width != axes || dt != native_step) fail("wrong geometry or clock");
    if (std::ifstream(file_name).good()) fail("output already exists");
    output.open(file_name, std::ios::binary | std::ios::out);
    if (!output) fail("could not open native state output");
    output.write("W01RAW1\0", 8);
    put(std::uint32_t{1}); put(std::uint32_t{axes}); put(native_step);
    for (int k = 0; k < axes; ++k) {
        int external = 0, axis = -1;
        if (!(config >> external >> axis)) fail("missing axis");
        const int expected_id = k < 128 ? 65 + k / 2 : 129;
        const int expected_axis = k < 128 ? k % 2 : 1;
        if (external != expected_id || axis != expected_axis) fail("unexpected C64R1 active axis");
        int slot = -1;
        for (int i = 0; i < count; ++i) {
            if (ids[i] == external) {
                if (slot != -1) fail("duplicate native ID");
                slot = i;
            }
        }
        if (slot < 0) fail("missing native ID");
        slots[k] = 3 * slot + axis;
        put(std::int32_t(external)); put(std::int32_t(axis)); put(x[slots[k]]);
    }
    std::string extra;
    if ((config >> extra) || !output) fail("unexpected configuration suffix or header write error");
    if (std::atexit(flush_rows) != 0) fail("could not register final native state flush");
    initialized = true;
}

void record(int cycle, double t, double dt, const double* x, const double* v) {
    if (!initialized || cycle != previous_cycle + 1 || dt != native_step ||
        !std::isfinite(t) || std::abs(t - cycle*native_step) > 4e-12) fail("incomplete native clock");
    auto& row = rows[buffered];
    row.cycle = cycle;
    row.time = t;
    for (int k = 0; k < axes; ++k) {
        row.q[k] = x[slots[k]];
        row.vminus[k] = v[slots[k]];
        if (!std::isfinite(row.q[k]) || !std::isfinite(row.vminus[k])) fail("nonfinite state");
    }
    if (++buffered == rows.size()) flush_rows();
    previous_cycle = cycle;
}
}  // namespace

extern "C" void dependent_contact_step_(int* n,int* cy,double* t,double* dt1,double* dt2,
                                       double* x,double* v,double* m,int* ids,int* np,int* nt) {
    if (!initialized) open_state(*n, ids, x);
    w01_panel_step_(n,cy,t,dt1,dt2,x,v,m,ids,np,nt);
}

extern "C" void __wrap_correct_(int* n,int* cy,double* t,double* dt2,double* dt1,double* x,
                                double* d,double* v,double* m,double* a) {
    w01_panel_correct_(n,cy,t,dt2,dt1,x,d,v,m,a);
    record(*cy,*t,*dt2,x,v);
}
