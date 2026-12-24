/* EJS01 C144 XY intercept at the native OpenRadioss FORCE call.
 *
 * Link the archived double-precision GNU/Linux Engine with
 * -Wl,--wrap=__force_mod_MOD_force. No c144_intercept.cfg means passthrough
 * to the stock CLOAD evaluation for an identical-Engine timing control.
 * When enabled, use the XY table and audit format of the Windows USERWI
 * fixture and one additional little-endian binary64 [216, 3] file,
 * c144_intercept_coordinates.f64, in the table's node order.
 */

#define _POSIX_C_SOURCE 200809L
#include <errno.h>
#include <limits.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>

#define NODE_COUNT 216
#define XY_COLUMNS (2 * NODE_COUNT)
#define AUDIT_COLUMNS (XY_COLUMNS + 3)

/* All FORCE arguments are by-reference with explicit-shape real arrays.
 * Opaque arrays and derived types pass through without interpretation.
 */
#define FORCE_ARGS \
    void *nibcld, void *ib, void *lfaccld, void *fac, void *snpc, \
    void *npc, void *stf, void *tf, double *a, const double *v, \
    const double *x, void *skews, void *ar, void *vr, void *nsensor, \
    void *sensor_tab, double *wfexc, void *iadc, void *lsky, void *fsky, \
    void *fext, void *h3d_data, const int *cptreac, double *fthreac, \
    const int *nodreac, void *th_surf, void *dpl0cld, void *vel0cld, \
    void *d, void *dr, void *nconld, const int *numnod, void *nfunct, \
    void *anim_v, void *outp_v, void *iparit, const double *tt, \
    const double *dt1, const int *n2d, void *wfext, const int *impl_s, \
    void *python, void *nodes

#define STOCK_CALL_ARGS \
    nibcld, ib, lfaccld, fac, snpc, npc, stf, tf, a, v, x, skews, ar, vr, \
    nsensor, sensor_tab, wfexc, iadc, lsky, fsky, fext, h3d_data, cptreac, \
    fthreac, nodreac, th_surf, dpl0cld, vel0cld, d, dr, nconld, numnod, \
    nfunct, anim_v, outp_v, iparit, tt, dt1, n2d, wfext, impl_s, python, nodes

void __real___force_mod_MOD_force(FORCE_ARGS);

static int initialized, enabled, row_count, audit_stride, native_nodes, knot_stride;
static int last_cycle = -1, offsets[NODE_COUNT];
static double dt_s, *table, audit_row[AUDIT_COLUMNS];
static FILE *audit;

static void fail(const char *message)
{
    fprintf(stderr, "EJS_C144_BINARY_FORCE: %s\n", message);
    exit(92);
}

static void close_audit(void)
{
    if (audit && fclose(audit)) fail("cannot close c144_intercept_applied.f64");
    audit = NULL;
}

static void write_audit(int cycle, double clock)
{
    audit_row[0] = cycle;
    audit_row[1] = clock;
    if (fwrite(audit_row, sizeof *audit_row, AUDIT_COLUMNS, audit) != AUDIT_COLUMNS)
        fail("cannot write c144_intercept_applied.f64");
}

static void read_coordinates(int n, const double *native)
{
    double coords[NODE_COUNT][3];
    FILE *file = fopen("c144_intercept_coordinates.f64", "rb");
    if (!file || fread(coords, sizeof coords[0], NODE_COUNT, file) != NODE_COUNT ||
        fgetc(file) != EOF || ferror(file) || fclose(file))
        fail("expected 216 XYZ triples in c144_intercept_coordinates.f64");

    for (int slot = 0; slot < NODE_COUNT; ++slot) {
        int match = -1;
        for (int node = 0; node < n; ++node) {
            double distance_squared = 0.;
            for (int axis = 0; axis < 3; ++axis) {
                double distance = native[3 * (size_t)node + axis] - coords[slot][axis];
                distance_squared += distance * distance;
            }
            if (distance_squared <= 4.e-20) {
                if (match >= 0) fail("ambiguous cold-start rubber coordinate");
                match = node;
            }
        }
        if (match < 0) fail("rubber node absent from cold-start native coordinates");
        for (int i = 0; i < slot; ++i) {
            if (offsets[i] == match) fail("duplicate mapped native node");
        }
        offsets[slot] = match;
    }
}

static void initialize(int n, double clock, const double *coords)
{
    initialized = 1;
    FILE *file = fopen("c144_intercept.cfg", "r");
    if (!file) {
        if (errno == ENOENT) return;
        fail("cannot open c144_intercept.cfg");
    }
    int rubber_nodes, ids[NODE_COUNT];
    char header[256], extra;
    knot_stride = 2;
    if (!fgets(header, sizeof header, file)) fail("cannot read c144_intercept.cfg header");
    const int fields = sscanf(header, "%lf%d%d%d%d %c", &dt_s, &row_count, &rubber_nodes,
                              &audit_stride, &knot_stride, &extra);
    if ((fields != 4 && fields != 5) || (knot_stride != 1 && knot_stride != 2) ||
        !isfinite(dt_s) || fabs(dt_s - 1.e-6) > 1.e-16 ||
        row_count < 2 || row_count > INT_MAX / 2 || rubber_nodes != NODE_COUNT || audit_stride < 0)
        fail("invalid c144_intercept.cfg header");
    for (int i = 0; i < NODE_COUNT; ++i) {
        if (fscanf(file, "%d", &ids[i]) != 1 || ids[i] <= 0)
            fail("invalid configured rubber ID");
        for (int j = 0; j < i; ++j) {
            if (ids[i] == ids[j]) fail("duplicate configured rubber ID");
        }
    }
    if (fscanf(file, " %c", &extra) == 1 || ferror(file) || fclose(file))
        fail("invalid end of c144_intercept.cfg");
    if (!isfinite(clock) || clock < 0. || clock > 1.1 * dt_s || n < NODE_COUNT)
        fail("coordinate matching requires cold-start coordinates");
    read_coordinates(n, coords);
    native_nodes = n;

    file = fopen("c144_intercept_xy.f64", "rb");
    size_t count = (size_t)row_count * XY_COLUMNS;
    if (!file || fseeko(file, 0, SEEK_END) ||
        ftello(file) != (int64_t)count * (int64_t)sizeof *table || fseeko(file, 0, SEEK_SET))
        fail("invalid c144_intercept_xy.f64 length");
    table = malloc(count * sizeof *table);
    if (!table || fread(table, sizeof *table, count, file) != count || fclose(file))
        fail("cannot preload c144_intercept_xy.f64");
    for (size_t i = 0; i < count; ++i) {
        if (!isfinite(table[i]) || (i < XY_COLUMNS && table[i] != 0.))
            fail("nonfinite value or nonzero first intercept row");
    }
    if (audit_stride) {
        audit = fopen("c144_intercept_applied.f64", "wb");
        if (!audit || atexit(close_audit)) fail("cannot initialize intercept audit");
        if (clock > .5 * dt_s) write_audit(0, 0.);
    }
    enabled = 1;
    fprintf(stderr, "EJS_C144_BINARY_FORCE: mapped %d rubber nodes, rows=%d audit_stride=%d\n",
            NODE_COUNT, row_count, audit_stride);
}

static int bracket(double clock)
{
    if (clock <= 0.) return 0;
    int k = (int)(clock / (knot_stride * dt_s));
    return k < row_count - 1 ? k : row_count - 2;
}

static void add_intercept(int n, double clock, double step, const double *velocity,
                          double *forces, double *work_rate, int reaction_count,
                          const int *reaction_map, double *reaction)
{
    const int terminal = knot_stride * (row_count - 1);
    if (!isfinite(clock) || clock < 0. || clock / dt_s > terminal + .1 ||
        !isfinite(step) || n != native_nodes || reaction_count < NODE_COUNT)
        fail("native clock, nodes, or reaction count is invalid");
    const int cycle = (int)llround(clock / dt_s);
    if (fabs(clock - cycle * dt_s) > dt_s * 2.e-5 ||
        (cycle && fabs(step - dt_s) > dt_s * 1.e-8) ||
        (last_cycle >= 0 && cycle != last_cycle + 1))
        fail("nonconsecutive native fixed timestep");
    last_cycle = cycle;

    const double period = knot_stride * dt_s;
    const int lower = bracket(clock);
    const double alpha = (clock - lower * period) / period;
    const double prior_clock = clock - step;
    const int prior_lower = bracket(prior_clock);
    const double prior_alpha = (prior_clock - prior_lower * period) / period;
    const double *current_row = table + (size_t)lower * XY_COLUMNS;
    const double *prior_row = table + (size_t)prior_lower * XY_COLUMNS;
    double work = 0.;
    for (int slot = 0; slot < NODE_COUNT; ++slot) {
        const int node = offsets[slot];
        const int reaction_slot = reaction_map[node] - 1;
        if (reaction_slot < 0 || reaction_slot >= reaction_count)
            fail("configured rubber node is missing its native reaction channel");
        for (int axis = 0; axis < 2; ++axis) {
            const int column = 2 * slot + axis;
            const double force = knot_stride == 1 ? table[(size_t)cycle * XY_COLUMNS + column] :
                                 current_row[column] + alpha * (current_row[column + XY_COLUMNS] - current_row[column]);
            const double previous = knot_stride == 1 ? table[(size_t)(cycle ? cycle - 1 : 0) * XY_COLUMNS + column] :
                                    prior_row[column] + prior_alpha * (prior_row[column + XY_COLUMNS] - prior_row[column]);
            const size_t index = 3 * (size_t)node + axis;
            const double impulse = force * step;
            forces[index] += force;
            reaction[6 * (size_t)reaction_slot + axis] += impulse;
            work += .5 * (previous + force) * velocity[index];
            if (audit) audit_row[column + 2] += impulse;
        }
    }
    if (!isfinite(work)) fail("nonfinite correction work");
    *work_rate += work;
    if (audit) {
        audit_row[AUDIT_COLUMNS - 1] += work * dt_s;
        if (cycle % audit_stride == 0) write_audit(cycle, clock);
        if ((cycle % 1024 == 0 || cycle >= terminal - 1) && fflush(audit))
            fail("cannot flush intercept audit");
    }
}

void __wrap___force_mod_MOD_force(FORCE_ARGS)
{
    __real___force_mod_MOD_force(STOCK_CALL_ARGS);
    if (!initialized) initialize(*numnod, *tt, x);
    if (!enabled) return;
    if (*n2d == 1 || *impl_s) fail("expected explicit non-axisymmetric EJS01");
    add_intercept(*numnod, *tt, *dt1, v, a, wfexc, *cptreac, nodreac, fthreac);
}
