/* Stock Windows OpenRadioss USERWI for phase-conditioned nominal GP and optional live feedback. */
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define API __declspec(dllexport)
#ifndef FREE_NODES
#define FREE_NODES 112
#endif
#define COMPONENTS (2 * FREE_NODES + 3)
#define NOMINAL_STEPS 5
#define INITIAL_DT 4e-7
#define PHASE_STRIDE 2
#define WINDOW_MAX_BINS 50000
#define KERNEL_RADIUS 4

enum feedback_mode { NO_FEEDBACK, GLOBAL_FEEDBACK, PLATE_FEEDBACK, BALANCED_PLATE_FEEDBACK };

struct section {
    int64_t begin, end, first, stride, centers;
    double *alpha;
};

static void (*select_nodes)(int *, int *);
static FILE *phase_file, *feedback_file, *nominal_file;
#ifdef PAD_ACTIVE_TAPE
static double *nominal_tape;
static int64_t section_count, model_bins, previous_bin = -1;
#else
static struct section *sections;
static int64_t section_count, model_bins, section_slot, previous_bin = -1;
#endif
static int initialized, last_cycle, kick_cycle, end_cycle, kick_node, kick_axis, kick_slot;
static int use_live_state, slots[FREE_NODES + 1];
static int plate_top[2];
static double slope_q, slope_v, kick_dv, feedback_work, nominal_work;
static double nominal[COMPONENTS], previous_nominal[COMPONENTS];
static double held_feedback[FREE_NODES][2], previous_feedback[FREE_NODES][2];

static void fail(const char *message) {
    fprintf(stderr, "THRESHOLD_AUTONOMOUS_GP: %s\n", message);
    fflush(stderr);
    exit(91);
}

/* Windows resolves this full symbol set eagerly even when using stock models. */
#define UNUSED(name) API void name(void) { fail("unexpected " #name); }
UNUSED(ST_LECG)
UNUSED(ST_LECGUSER)
UNUSED(ST_LECM)
UNUSED(ST_LECR)
UNUSED(ST_LECM99)
UNUSED(ST_LECSEN)
UNUSED(ST_RINIUSER)
UNUSED(ST_SINIUSR)
UNUSED(ST_GET_USERBUF_VAR)
UNUSED(ENG_RUSER)
UNUSED(ENG_SIGEPS)
UNUSED(ENG_SIGEPSC)
UNUSED(ENG_FLAW)
UNUSED(ENG_FLAWC)
UNUSED(ENG_SUSER)
UNUSED(ENG_USERINT)
UNUSED(ENG_GET_UINTBUF_VAR)
UNUSED(ENG_USER_SENS)
UNUSED(ENG_GET_LAWC_USER_VAR)
UNUSED(ENG_SIGEPS99C)
UNUSED(ENG_SET_LAWC_USER_VAR)
UNUSED(ENG_GET_LAW_USER_VAR)
UNUSED(ENG_SIGEPS99)
UNUSED(ENG_SET_LAW_USER_VAR)

API void userlib_id(int *version) { *version = 1301501259; }
API void set_callback(void *callbacks[200]) {
    select_nodes = (void (*)(int *, int *))callbacks[72];
}

static void starter_message(const char *root, int length) {
    char name[256];
    if (length < 1 || length > 200) fail("invalid Starter root name");
    snprintf(name, sizeof name, "SO%.*s_0001.scr", length, root);
    FILE *stream = fopen(name, "w");
    if (!stream || fputs("Threshold autonomous GP USERWI\n", stream) < 0 || fclose(stream))
        fail("Starter USERWI report");
}

API void ST_USERWIS_INI(char *root, int *rootlen, int *parameters, int *n,
                      int *ids, double *x, double *v, double *vr, double *m,
                      double *inertia, int *nreal, int *nint) {
    *nreal = 1;
    *nint = 1;
    starter_message(root, *rootlen);
}

API void ST_USERWIS(char *root, int *rootlen, int *n, int *ids, double *x,
                  double *v, double *vr, double *m, double *inertia,
                  int *nreal, int *nint, double *realbuf, int *intbuf) {
    if (*n < FREE_NODES + 1 || !select_nodes) fail("Starter node list or callback ABI");
    select_nodes(ids, n);
    starter_message(root, *rootlen);
}

static void check_eof(FILE *stream, const char *message) {
    if (fgetc(stream) != EOF || ferror(stream)) fail(message);
}

#ifdef PAD_ACTIVE_TAPE
/* The angle/phase GP posterior is evaluated once on the native 2 us bins. */
static void load_model(void) {
    model_bins = end_cycle / NOMINAL_STEPS;
    if (model_bins < 1 || model_bins > WINDOW_MAX_BINS || model_bins * NOMINAL_STEPS != end_cycle)
        fail("invalid nominal prediction clock");
    FILE *stream = fopen("nominal_bins.f64", "rb");
    if (!stream) fail("open frozen nominal prediction");
    size_t count = (size_t)model_bins * COMPONENTS;
    nominal_tape = malloc(count * sizeof *nominal_tape);
    if (!nominal_tape || fread(nominal_tape, sizeof *nominal_tape, count, stream) != count)
        fail("allocate or read frozen nominal prediction");
    check_eof(stream, "unexpected nominal bin file length");
    if (fclose(stream)) fail("close nominal bin file");
}

static void predict_nominal(int cycle) {
    int64_t bin = cycle / NOMINAL_STEPS;
    if (bin == model_bins || bin == previous_bin) return;
    if (bin != previous_bin + 1) fail("nominal GP skipped a native bin");
    memcpy(nominal, nominal_tape + bin * COMPONENTS, sizeof nominal);
    for (int j = 0; j < COMPONENTS; ++j)
        if (!isfinite(nominal[j])) fail("non-finite nominal GP prediction");
    previous_bin = bin;
}

static void free_model(void) {
    free(nominal_tape);
}
#else
static void read_field(FILE *stream, void *value, size_t size) {
    if (fread(value, size, 1, stream) != 1) fail("truncated nominal GP model");
}

static void load_model(void) {
    FILE *stream = fopen("nominal_gp.bin", "rb");
    char magic[8];
    int32_t components, steps;
    double interval;
    if (!stream) fail("open nominal GP model");
    read_field(stream, magic, sizeof magic);
    read_field(stream, &components, sizeof components);
    read_field(stream, &steps, sizeof steps);
    read_field(stream, &model_bins, sizeof model_bins);
    read_field(stream, &interval, sizeof interval);
    read_field(stream, &section_count, sizeof section_count);
    if (memcmp(magic, "PADNGP1", 8) || components != COMPONENTS || steps != NOMINAL_STEPS
            || !isfinite(interval) || fabs(interval - NOMINAL_STEPS * INITIAL_DT) > 1e-18
            || model_bins < 1 || model_bins > WINDOW_MAX_BINS || model_bins * NOMINAL_STEPS != end_cycle
            || section_count < 1 || section_count > model_bins)
        fail("invalid nominal GP header, dimensions or time interval");

    sections = calloc((size_t)section_count, sizeof *sections);
    if (!sections) fail("allocate nominal GP sections");
    int64_t boundary = 0, total_centers = 0;
    for (int64_t i = 0; i < section_count; ++i) {
        struct section *section = &sections[i];
        read_field(stream, &section->begin, sizeof section->begin);
        read_field(stream, &section->end, sizeof section->end);
        read_field(stream, &section->first, sizeof section->first);
        read_field(stream, &section->stride, sizeof section->stride);
        read_field(stream, &section->centers, sizeof section->centers);
        if (section->begin != boundary || section->end <= boundary || section->end > model_bins
                || section->first < 0 || section->first >= model_bins
                || section->stride < 1 || section->stride > model_bins
                || section->centers < 1 || section->centers > model_bins)
            fail("invalid nominal GP section metadata");

        int64_t radius = KERNEL_RADIUS * section->stride;
        int64_t last = section->first + (section->centers - 1) * section->stride;
        total_centers += section->centers;
        if (last >= model_bins || section->first - radius >= section->begin
                || last + radius < section->end || total_centers > 10 * model_bins)
            fail("nominal GP section does not cover its bins or has too many centers");
        size_t count = (size_t)section->centers * COMPONENTS;
        section->alpha = malloc(count * sizeof *section->alpha);
        if (!section->alpha) fail("allocate nominal GP coefficients");
        read_field(stream, section->alpha, count * sizeof *section->alpha);
        for (size_t j = 0; j < count; ++j)
            if (!isfinite(section->alpha[j])) fail("non-finite nominal GP coefficient");
        boundary = section->end;
    }
    if (boundary != model_bins) fail("nominal GP model does not cover the time horizon");
    check_eof(stream, "unexpected nominal GP file length");
    if (fclose(stream)) fail("close nominal GP model");
}

static void predict_nominal(int cycle) {
    int64_t bin = cycle / NOMINAL_STEPS;
    if (bin == model_bins || bin == previous_bin) return;  /* Hold at the end guard. */
    if (bin != previous_bin + 1) fail("nominal GP skipped a native bin");
    while (section_slot + 1 < section_count && bin >= sections[section_slot].end)
        ++section_slot;
    const struct section *section = &sections[section_slot];
    if (bin < section->begin || bin >= section->end) fail("nominal GP bin outside model section");
    int64_t middle = (bin - section->first) / section->stride;
    int64_t radius = KERNEL_RADIUS * section->stride;
    memset(nominal, 0, sizeof nominal);
    for (int64_t i = middle - KERNEL_RADIUS; i <= middle + KERNEL_RADIUS; ++i) {
        if (i < 0 || i >= section->centers) continue;
        int64_t distance = llabs(bin - section->first - i * section->stride);
        if (distance >= radius) continue;
        double r = (double)distance / (double)radius;
        double gap = 1. - r;
        double gap2 = gap * gap;
        double weight = (gap2 * gap2) * (1. + 4. * r);
        const double *alpha = section->alpha + i * COMPONENTS;
        for (int j = 0; j < COMPONENTS; ++j) nominal[j] += weight * alpha[j];
    }
    for (int j = 0; j < COMPONENTS; ++j)
        if (!isfinite(nominal[j])) fail("non-finite nominal GP prediction");
    previous_bin = bin;
}

static void free_model(void) {
    for (int64_t i = 0; i < section_count; ++i) free(sections[i].alpha);
    free(sections);
}
#endif

static void initialize(int cycle, int count, const int *ids, const double *mass, const double *inertia) {
    FILE *config = fopen("threshold_pd.cfg", "r");
    int stride;
    if (!config || fscanf(config, "%d%d%d%d%d%d%lf%lf%lf", &kick_cycle, &end_cycle,
            &kick_node, &kick_axis, &stride, &use_live_state, &slope_q, &slope_v, &kick_dv) != 9
            || cycle != 0 || kick_cycle <= cycle || end_cycle <= kick_cycle
            || kick_axis < 0 || kick_axis > 1 || stride != PHASE_STRIDE
            || use_live_state < NO_FEEDBACK || use_live_state > BALANCED_PLATE_FEEDBACK
            || !isfinite(slope_q) || !isfinite(slope_v) || !isfinite(kick_dv))
        fail("invalid config or initial clock");
    kick_slot = -1;
    for (int i = 0; i <= FREE_NODES; ++i) {
        int external_id;
        if (fscanf(config, "%d", &external_id) != 1) fail("missing free-node or plate master ID");
        int j = 0;
        while (j < count && ids[j] != external_id) ++j;
        if (j == count || !isfinite(mass[j]) || mass[j] <= 0.) fail("invalid load node or mass");
        for (int k = 0; k < i; ++k)
            if (slots[k] == j) fail("duplicate load node ID");
        slots[i] = j;
        if (i < FREE_NODES && external_id == kick_node) kick_slot = i;
    }
    if (use_live_state >= PLATE_FEEDBACK) {
        for (int i = 0; i < 2; ++i) {
            int external_id;
            if (fscanf(config, "%d", &external_id) != 1) fail("missing plate top node ID");
            int j = 0;
            while (j < count && ids[j] != external_id) ++j;
            if (j == count || (i == 1 && j == plate_top[0])) fail("invalid plate top node ID");
            for (int k = 0; k <= FREE_NODES; ++k)
                if (j == slots[k]) fail("plate top node must be distinct from the load nodes");
            plate_top[i] = j;
        }
    }
    if (fclose(config)) fail("close feedback configuration");
    if (kick_slot < 0) fail("kick must act on a selected free node");
    if (!isfinite(inertia[slots[FREE_NODES]]) || inertia[slots[FREE_NODES]] <= 0.)
        fail("invalid plate master inertia");

    load_model();
    if (use_live_state && !(phase_file = fopen("phase_anchor_xy.f64", "rb"))) fail("open feedback phase history");
    feedback_file = fopen("pd_applied.f64", "wb");
    nominal_file = fopen("nominal_applied.f64", "wb");
    if (!feedback_file || !nominal_file) fail("open force audit histories");
    fprintf(stderr, "THRESHOLD_AUTONOMOUS_GP: %d nominal bins, %d sections, %d components, feedback=%d\n",
            (int)model_bins, (int)section_count, COMPONENTS, use_live_state);
    fflush(stderr);
    initialized = 1;
}

static double add_component(double force, double *assembled, double velocity,
                            double dt, double *previous, double *work) {
    double before = *assembled;
    *assembled += force;
    double actual = *assembled - before;
    if (!isfinite(actual)) fail("non-finite actuator force or moment");
    *work += .5 * (*previous + actual) * velocity * dt;
    *previous = actual;
    return actual;
}

static double apply_nominal(int cycle, double time, double dt, const double *v, const double *vr,
                            double *a, double *ar) {
    predict_nominal(cycle);
    double row[3 + COMPONENTS] = {cycle, time, 0.};
    double delta_work = 0.;
    for (int i = 0; i <= FREE_NODES; ++i) {
        for (int axis = 0; axis < 2; ++axis) {
            int j = 3 * slots[i] + axis;
            int k = 2 * i + axis;
            row[3 + k] = add_component(nominal[k], &a[j], v[j], dt, &previous_nominal[k], &delta_work);
        }
    }
    int jz = 3 * slots[FREE_NODES] + 2;
    int k = COMPONENTS - 1;
    row[3 + k] = add_component(nominal[k], &ar[jz], vr[jz], dt, &previous_nominal[k], &delta_work);
    nominal_work += delta_work;
    row[2] = nominal_work;
    if (fwrite(row, sizeof row, 1, nominal_file) != 1) fail("write nominal force audit");
    return delta_work;
}

/* Remove the force and moment at the update frame while preserving local force components. */
static void balance_feedback(const double *x, const double *mass) {
    double total_mass = 0., center_x = 0., center_y = 0., total_fx = 0., total_fy = 0.;
    for (int i = 0; i < FREE_NODES; ++i) {
        int slot = slots[i], j = 3 * slot;
        double m = mass[slot];
        total_mass += m;
        center_x += m * x[j];
        center_y += m * x[j + 1];
        total_fx += held_feedback[i][0];
        total_fy += held_feedback[i][1];
    }
    center_x /= total_mass;
    center_y /= total_mass;
    double angular_inertia = 0., moment = 0.;
    for (int i = 0; i < FREE_NODES; ++i) {
        int slot = slots[i], j = 3 * slot;
        double rx = x[j] - center_x, ry = x[j + 1] - center_y;
        angular_inertia += mass[slot] * (rx * rx + ry * ry);
        moment += rx * held_feedback[i][1] - ry * held_feedback[i][0];
    }
    if (!isfinite(moment) || !isfinite(angular_inertia) || angular_inertia <= 0.)
        fail("degenerate free-node wrench projection");
    double ax = total_fx / total_mass, ay = total_fy / total_mass;
    double angular_accel = moment / angular_inertia;
    for (int i = 0; i < FREE_NODES; ++i) {
        int slot = slots[i], j = 3 * slot;
        held_feedback[i][0] -= mass[slot] * (ax - angular_accel * (x[j + 1] - center_y));
        held_feedback[i][1] -= mass[slot] * (ay + angular_accel * (x[j] - center_x));
    }
}

static void plate_feedback(const double *x, const double *v, const double *mass,
                           const double anchor[FREE_NODES][6], int update,
                           double *q_power, double *v_power) {
    int master = 3 * slots[FREE_NODES], left = 3 * plate_top[0], right = 3 * plate_top[1];
    double dx = x[right] - x[left], dy = x[right + 1] - x[left + 1];
    double length2 = dx * dx + dy * dy;
    if (!isfinite(length2) || length2 <= 0.) fail("invalid plate axis");
    double length = sqrt(length2), c = dx / length, s = dy / length;
    double omega = (dx * (v[right + 1] - v[left + 1]) - dy * (v[right] - v[left])) / length2;
    for (int i = 0; i < FREE_NODES; ++i) {
        int slot = slots[i], j = 3 * slot;
        double rx = x[j] - x[master], ry = x[j + 1] - x[master + 1];
        double vx = v[j] - v[master] + omega * ry;
        double vy = v[j + 1] - v[master + 1] - omega * rx;
        double eqx = c * rx + s * ry - anchor[i][0];
        double eqy = -s * rx + c * ry - anchor[i][1];
        double evx = c * vx + s * vy - anchor[i][2];
        double evy = -s * vx + c * vy - anchor[i][3];
        if (!isfinite(eqx) || !isfinite(eqy) || !isfinite(evx) || !isfinite(evy)
                || !isfinite(anchor[i][4]) || !isfinite(anchor[i][5])) fail("non-finite plate-frame phase or state");
        *q_power += eqx * eqx + eqy * eqy;
        *v_power += evx * evx + evy * evy;
        if (update) {
            double fx = mass[slot] * (anchor[i][4] + slope_q * eqx + slope_v * evx);
            double fy = mass[slot] * (anchor[i][5] + slope_q * eqy + slope_v * evy);
            held_feedback[i][0] = c * fx - s * fy;
            held_feedback[i][1] = s * fx + c * fy;
        }
    }
    if (update && use_live_state == BALANCED_PLATE_FEEDBACK) balance_feedback(x, mass);
}

static double apply_feedback(int cycle, double time, double dt, const double *x, const double *v,
                             const double *mass, double *a) {
    if (cycle < kick_cycle) return 0.;
    int after_kick = cycle > kick_cycle;
    int apply_live_feedback = use_live_state && after_kick;
    int update = apply_live_feedback && (cycle - kick_cycle - 1) % PHASE_STRIDE == 0;
    double anchor[FREE_NODES][6];  /* qx, qy, vminus_x, vminus_y, teacher acceleration x and y. */
    if (apply_live_feedback && fread(anchor, sizeof anchor, 1, phase_file) != 1)
        fail("truncated feedback phase history");

    double row[6 + 2 * FREE_NODES] = {cycle, time, 0., 0., 0., 0.};
    double q_power = 0., v_power = 0., delta_work = 0.;
    if (apply_live_feedback && use_live_state >= PLATE_FEEDBACK)
        plate_feedback(x, v, mass, anchor, update, &q_power, &v_power);
    for (int i = 0; i < FREE_NODES; ++i) {
        int slot = slots[i];
        for (int axis = 0; axis < 2; ++axis) {
            int j = 3 * slot + axis;
            if (apply_live_feedback && use_live_state == GLOBAL_FEEDBACK) {
                double eq = x[j] - anchor[i][axis];
                double ev = v[j] - anchor[i][axis + 2];
                double bias = anchor[i][axis + 4];
                if (!isfinite(eq) || !isfinite(ev) || !isfinite(bias)) fail("non-finite phase or state");
                q_power += eq * eq;
                v_power += ev * ev;
                if (update) held_feedback[i][axis] = mass[slot] * (bias + slope_q * eq + slope_v * ev);
            }
            double force = held_feedback[i][axis];
            int kicked = !after_kick && i == kick_slot && axis == kick_axis;
            if (kicked) force += mass[slot] * kick_dv / INITIAL_DT;
            double actual = add_component(force, &a[j], v[j], dt, &previous_feedback[i][axis], &delta_work);
            if (kicked) row[4] = actual;
            row[6 + 2 * i + axis] = actual;
        }
    }
    feedback_work += delta_work;
    row[2] = sqrt(q_power / FREE_NODES);
    row[3] = sqrt(v_power / FREE_NODES);
    row[5] = feedback_work;
    if (fwrite(row, sizeof row, 1, feedback_file) != 1) fail("write feedback and pulse audit");
    return delta_work;
}

API void ENG_USERWI(char *root, int *rootlen, int *nreal, int *nint, int *n,
                   int *native_cycle, int *lenwa, int *ints, int *ids, double *tt,
                   double *dt1, double *dt2, double *user_energy, double *external_work,
                   double *user, double *d, double *x, double *v, double *vr, double *mass,
                   double *inertia, double *stiff, double *rstiff, double *a, double *ar,
                   double *wa) {
    if (!isfinite(*tt)) fail("non-finite native time");
    int cycle = (int)llround(*tt / INITIAL_DT);
    if (fabs(*tt - cycle * INITIAL_DT) > 5e-12 || !isfinite(*dt1)
            || (cycle > 0 && fabs(*dt1 - INITIAL_DT) > 1e-15)) fail("unexpected native step");
    if (!initialized) initialize(cycle, *n, ids, mass, inertia);
    else if (cycle != last_cycle + 1) fail("native cycle discontinuity");
    last_cycle = cycle;
    *dt2 = INITIAL_DT;
    if (cycle > end_cycle) return;  /* The extra archive guard only advances the native clock. */

    *external_work += apply_nominal(cycle, *tt, *dt1, v, vr, a, ar);
    *external_work += apply_feedback(cycle, *tt, *dt1, x, v, mass, a);
    if (cycle == end_cycle) {
        if (phase_file) {
            check_eof(phase_file, "unexpected phase history length");
            if (fclose(phase_file)) fail("close feedback phase input");
        }
        if (fclose(nominal_file) || fclose(feedback_file)) fail("close force audit histories");
        free_model();
    }
}
