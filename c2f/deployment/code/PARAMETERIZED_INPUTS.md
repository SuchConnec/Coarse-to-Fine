# Parameterized contact inputs v03

```python
from parameterized_inputs import prepare_case

folder = prepare_case(plan['cases']['SRV001']['record'], 6, output_root / 'SRV001/n6')
fine_folder = prepare_case(plan['cases']['SRV001']['record'], 120, output_root / 'SRV001/n120')
```

`prepare_case(record, n, destination) -> pathlib.Path` generates one mesh's physical inputs. Importing or calling it does not run FEM. Deploy `parameterized_inputs.py` together with the complete `_parameterized_core/` directory. No original dataset, historical study module, external source directory, native helper, or platform launcher is needed.

Runtime: Python 3.10+, NumPy and SciPy. Regression environment: Python 3.10.20, NumPy 2.2.6, SciPy 1.15.3. Numerical linear algebra libraries can affect final floating-point digits; validation records raw SHA-256, LF-normalized SHA-256, and numerical comparison separately.

Required record fields:

| Field | Contract |
|---|---|
| `id` | Nonempty ASCII letters, digits, underscores, dots or hyphens |
| `pair` | `CC`, `CQ`, `EQ`, `QQ` |
| `axis_ratios` | Two positive finite numbers; square entries equal 1 |
| `initial_angles_deg` | Two finite angles; square entries equal 0 |
| `offset_m` | Finite signed vertical center offset in metres |
| `radius_m` | 0.08 |
| `relative_speed_m_s` | 80 |
| `initial_surface_gap_m` | 0.005 |
| `friction` | 0 |

Optional JSON fields such as `split` remain in the record and signature. `CC` covers the reporting families CC, EC and EE through the two axis ratios. CQ uses a circle against an axis-aligned square; EQ uses an ellipse against the square. The fixed end time is 0.0024 s. Only integer n=6 and n=120 are accepted.

Each call regenerates the physical geometry, deck-rounded coordinates, NURBS interpolation/mortar projection, mesh-specific complete slave perimeter, and the Q4 mapping to the n6 material grid. CC uses the v143 certified support construction; square families use v117's flat-face placement. Both mesh levels use the inherited pressure values `[0.001, 1e8, 0.01]` and eight Gauss points per slave edge. Historical QQ003 is generated parametrically through the QQ branch, with separate regression against its repaired historical inputs.

Outputs in `destination`:

- `CONTACT_0000.rad`, `CONTACT_0001.rad`
- `otto_gpts.dat`, `otto_gpts.on`
- `mass_project.dat`, `mass_project.on`
- `diagnostic_mesh.dat`, `coverage_boundary.dat`
- `case.json`, `repaired_input.json`

The repaired receipt contains relative filename hashes, the record/n/end-time signature, mesh/contact audit and generator-source hashes. Output text uses LF. A repeated identical call verifies all hashes and returns without rewriting. Mismatched signatures, changed input files, and unbound nonempty destinations raise an exception. An existing historical receipt is not automatically accepted as a receipt from this module. Failed staging directories beside the destination are retained for diagnosis. Separate case/destination calls have no shared mutable record registry.

`_parameterized_core/source_provenance.json` records original file hashes, function/class line spans, extracted-source hashes, and the small orchestration/import adaptations. `geometry_validation_v03/extract_dependencies.py` can rebuild the extracted dependencies from the original sources using its explicit `--legacy-root` argument; that source tree is not required at runtime.

Validation evidence is in `FEM/deployment/geometry_validation_v03/report.json` and `REPORT.md`. Its scope is input-generation equivalence and portability checks; it is separate from the server's FEM trajectory/label/replay gate.

## Server preflight

```python
from geometry_preflight import run_preflight

report = run_preflight(dataset_root / 'preflight/geometry')
if not report['passed']:
    raise RuntimeError('Geometry preflight failed; inspect preflight/geometry/report.json')
```

The manager controls when to call this function. It takes the exact output directory; it does not append `preflight/geometry` itself. CLI equivalent:

```bash
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
python code/geometry_preflight.py --output-dir /data/batch/preflight/geometry
```

Ship these additional files with the generator:

- `code/geometry_preflight.py`
- `code/geometry_comparison.py` (shared with local regression)
- `validation/geometry_reference/manifest.json`
- `validation/geometry_reference/inputs.tar.gz` (original eight inputs plus record, 12 mesh sets)

Preflight compares CC/NC004, EC/NC001, EE/NC002, CQ/GS001, EQ/GS002 and QQ/GS003 at n6/n120. It regenerates inputs on a fresh server, compares all eight inputs with exact literal/integer token checks and floating-point tolerances `atol=1e-12, rtol=1e-10`, and records byte/LF hashes and maximum differences separately. Finite values and token counts are mandatory; it does not compare final solver trajectories. Numeric differences within tolerance can pass even when hashes differ across NumPy/SciPy builds.

`output_dir/report.json` is the current report. `output_dir/runs/<binding>/` retains a report, extracted references and `rebuilt/<case>/n<n>/` inputs for that binding. The binding contains reference hashes, generator/checker hashes, Python, NumPy, SciPy, platform and thread environment. Completed matching reports also verify every generated file hash before reuse. Changed bindings get separate run directories; corrupted prepared files fail without being overwritten. Failures return `passed: false` and persist their error details. The command-line exit status is 0 only for `passed: true`.

The module sets OMP/MKL/OPENBLAS environment variables to 1 before its numerical imports; set them before starting Python when numerical libraries may already have been imported by the manager. No external executable is launched. The local preflight contract test reuses the already validated meshes and forbids regeneration; native Linux / SciPy 1.14.1 acceptance remains the server invocation's result.
