/* Stock Windows OpenRadioss USERWI for the EJS01 C144 intercept in global XY.
 *
 * c144_intercept.cfg: dt_s row_count rubber_node_count audit_stride,
 * followed by 216 one-based node IDs in table order.
 * c144_intercept_xy.f64: little-endian binary64, [rows, 432], 2 * dt_s
 * between knots, time origin zero. Each row is Fx0 Fy0 ... Fx215 Fy215.
 * c144_intercept_applied.f64 (audit_stride > 0): little-endian binary64,
 * each row records cycle, actual time, 432 inclusive cumulative impulses
 * (N s), then cumulative external work (J). A zero row is always emitted.
 * This hook contributes only the intercept's XY force and external work.
 */

#include <limits.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>

#define API __declspec(dllexport)
#define RUBBER_NODES 216
#define XY_COLUMNS (2 * RUBBER_NODES)
#define AUDIT_COLUMNS (XY_COLUMNS + 3)

static void (*select_nodes)(int *, int *);
static double dt_s;
static int row_count, audit_stride;
static int node_ids[RUBBER_NODES], *slot_for_node;
static int configured, selected_count, last_cycle = -1, lower_knot;
static double cache[2][XY_COLUMNS], previous_force[XY_COLUMNS], audit_row[AUDIT_COLUMNS];
static FILE *table, *audit;

static void fail(const char *message)
{
    fprintf(stderr, "EJS_C144_BINARY_XY: %s\n", message);
    fflush(stderr);
    exit(91);
}

static void starter_message(const char *root, int rootlen, const char *message)
{
    char path[256];
    if (rootlen < 1 || rootlen > 200) fail("invalid Starter run name");
    int used = snprintf(path, sizeof path, "SO%.*s_0001.scr", rootlen, root);
    if (used < 0 || (size_t)used >= sizeof path) fail("Starter scratch path");
    FILE *log = fopen(path, "w");
    if (!log || fprintf(log, "EJS_C144_BINARY_XY: %s\n", message) < 0 || fclose(log))
        fail("write Starter scratch status");
}

/* The stock loader resolves these exports for all user libraries. */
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

API void userlib_id(int *version)
{
    *version = 1301501259;
}

API void set_callback(void *callbacks[200])
{
    select_nodes = (void (*)(int *, int *))callbacks[72];
}

static void read_config(void)
{
    if (configured) return;
    FILE *config = fopen("c144_intercept.cfg", "r");
    int rubber_count;
    if (!config || fscanf(config, "%lf%d%d%d", &dt_s, &row_count, &rubber_count, &audit_stride) != 4)
        fail("cannot read c144_intercept.cfg");
    if (!isfinite(dt_s) || fabs(dt_s - 1.e-6) > 1.e-16 ||
        row_count < 2 || row_count > INT_MAX / 2 ||
        rubber_count != RUBBER_NODES || audit_stride < 0)
        fail("invalid configuration field");
    for (int i = 0; i < RUBBER_NODES; ++i) {
        if (fscanf(config, "%d", &node_ids[i]) != 1 || node_ids[i] <= 0)
            fail("invalid rubber node ID");
        for (int j = 0; j < i; ++j) {
            if (node_ids[i] == node_ids[j]) fail("duplicate rubber node ID");
        }
    }
    char extra;
    if (fscanf(config, " %c", &extra) == 1 || ferror(config) || fclose(config))
        fail("invalid end of c144_intercept.cfg");
    configured = 1;
}

API void ST_USERWIS_INI(char *root, int *rootlen, int *parameters, int *n,
                      int *ids, double *x, double *v, double *vr, double *m,
                      double *inertia, int *nreal, int *nint)
{
    *nreal = 1;
    *nint = 1;
    starter_message(root, *rootlen, "initialized");
}

API void ST_USERWIS(char *root, int *rootlen, int *n, int *ids, double *x,
                  double *v, double *vr, double *m, double *inertia,
                  int *nreal, int *nint, double *realbuf, int *intbuf)
{
    read_config();
    if (!select_nodes || *n < RUBBER_NODES) fail("Starter node list or callback ABI");
    for (int i = 0; i < RUBBER_NODES; ++i) {
        int j = 0;
        while (j < *n && ids[j] != node_ids[i]) ++j;
        if (j == *n) fail("configured rubber node absent from Starter");
    }
    select_nodes(ids, n);
    starter_message(root, *rootlen, "selected the full node window");
}

static void read_knot(int knot)
{
    double *row = cache[knot % 2];
    if (fread(row, sizeof *row, XY_COLUMNS, table) != XY_COLUMNS)
        fail("short row in c144_intercept_xy.f64");
    for (int column = 0; column < XY_COLUMNS; ++column) {
        if (!isfinite(row[column])) fail("nonfinite value in c144_intercept_xy.f64");
        if (!knot && row[column] != 0.) fail("nonzero intercept at cycle zero");
    }
}

static void write_audit(int cycle, double clock)
{
    audit_row[0] = cycle;
    audit_row[1] = clock;
    if (fwrite(audit_row, sizeof *audit_row, AUDIT_COLUMNS, audit) != AUDIT_COLUMNS)
        fail("cannot write c144_intercept_applied.f64");
}

static void initialize(int cycle, int native_cycle, int n, const int *ids)
{
    if (n < RUBBER_NODES || cycle > 1) fail("Engine initial cycle or node selection");
    slot_for_node = calloc((size_t)n, sizeof *slot_for_node);
    if (!slot_for_node) fail("allocate Engine node mapping");
    int seen[RUBBER_NODES] = {0};
    int found = 0;
    for (int i = 0; i < n; ++i) {
        int slot = 0;
        while (slot < RUBBER_NODES && node_ids[slot] != ids[i]) ++slot;
        if (slot == RUBBER_NODES) {
            slot_for_node[i] = -1;
            continue;
        }
        if (seen[slot]) fail("duplicate Engine rubber node");
        seen[slot] = 1;
        slot_for_node[i] = slot;
        ++found;
    }
    if (found != RUBBER_NODES) fail("configured rubber node absent from Engine");
    selected_count = n;
    table = fopen("c144_intercept_xy.f64", "rb");
    if (!table || _fseeki64(table, 0, SEEK_END) ||
        _ftelli64(table) != (int64_t)row_count * XY_COLUMNS * (int64_t)sizeof(double) ||
        _fseeki64(table, 0, SEEK_SET))
        fail("c144_intercept_xy.f64 size or open failure");
    read_knot(0);
    read_knot(1);
    if (audit_stride) {
        audit = fopen("c144_intercept_applied.f64", "wb");
        if (!audit) fail("cannot open c144_intercept_applied.f64");
        if (cycle == 1) write_audit(0, 0.);
    }
    fprintf(stderr, "EJS_C144_BINARY_XY: first cycle=%d native_cycle=%d dt=%.17g rows=%d audit_stride=%d\n",
            cycle, native_cycle, dt_s, row_count, audit_stride);
    fflush(stderr);
}

API void ENG_USERWI(char *root, int *rootlen, int *nreal, int *nint, int *n,
                   int *native_cycle, int *lenwa, int *ints, int *ids, double *tt,
                   double *dt1, double *dt2, double *user_energy, double *external_work,
                   double *user, double *d, double *x, double *v, double *vr, double *mass,
                   double *inertia, double *stiff, double *rstiff, double *a, double *ar,
                   double *wa)
{
    read_config();
    int terminal_cycle = 2 * (row_count - 1);
    if (!isfinite(*tt) || *tt < 0. || *tt / dt_s > terminal_cycle + .1)
        fail("Engine time outside intercept table");
    int cycle = (int)llround(*tt / dt_s);
    if (fabs(*tt - cycle * dt_s) > dt_s * 2.e-5 ||
        (cycle > 0 && (!isfinite(*dt1) || fabs(*dt1 - dt_s) > dt_s * 1.e-8)))
        fail("Engine clock mismatch");
    if (last_cycle < 0) {
        initialize(cycle, *native_cycle, *n, ids);
    } else if (*n != selected_count || cycle != last_cycle + 1) {
        fail("Engine time-step or node-window discontinuity");
    }
    last_cycle = cycle;
    *dt2 = dt_s;
    int knot = cycle / 2;
    if (knot > lower_knot) {
        lower_knot = knot;
        if (knot + 1 < row_count) read_knot(knot + 1);
    }
    const double *lower = cache[knot % 2];
    const double *upper = cache[(knot + 1) % 2];
    double delta_work = 0.;
    for (int i = 0; i < *n; ++i) {
        int slot = slot_for_node[i];
        if (slot < 0) continue;
        if (ids[i] != node_ids[slot]) fail("Engine node order changed");
        for (int axis = 0; axis < 2; ++axis) {
            int column = 2 * slot + axis;
            size_t index = 3 * (size_t)i + axis;
            double force = cycle % 2 ? .5 * (lower[column] + upper[column]) : lower[column];
            double before = a[index];
            a[index] += force;
            double added = a[index] - before;
            delta_work += .5 * (previous_force[column] + added) * v[index];
            previous_force[column] = added;
            if (audit) audit_row[column + 2] += added * dt_s;
        }
    }
    delta_work *= dt_s;
    if (!isfinite(delta_work)) fail("nonfinite applied load or external work");
    *external_work += delta_work;
    if (audit) {
        audit_row[AUDIT_COLUMNS - 1] += delta_work;
        if (cycle % audit_stride == 0) write_audit(cycle, *tt);
        if ((cycle % 1024 == 0 || cycle >= terminal_cycle - 1) && fflush(audit))
            fail("cannot flush c144_intercept_applied.f64");
    }
}
