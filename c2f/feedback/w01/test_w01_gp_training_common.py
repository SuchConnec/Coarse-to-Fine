"""Check the common companion's physical signals, immutable publication and audit."""

from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np

from compact_w01_donor import PAYLOADS as CORE, compact_case_dir, compact_file_versions
from run_contact_stability_bound import DOF, NODE
import w01_gp_training_common as common


class CommonTrainingTest(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory(prefix="w01_common_test_", dir=Path(__file__).resolve().parents[1] / "tmp")
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.speed = 1.85
        self.compact = compact_case_dir(self.root, self.speed)
        self.compact.mkdir(parents=True)
        for name in (*CORE, "manifest.json"):
            (self.compact / name).write_text("{}", encoding="utf-8")

        time = common.native_times(18, common.REF_STEP)
        self.edge = np.array((0, 2e-6, 4e-6, time[-2] + common.REF_STEP/2))
        self.force = np.array(((11., -20., 7.), (-13., 21., 9.), (40., -73., 1.)))
        np.savez(self.compact / "interval_table.npz", edges_s=self.edge, force_n=self.force)
        (self.compact / "labels.json").write_text(json.dumps(dict(avg2us=dict(bins=3,
            coverage_end_s=float(self.edge[-1])))), encoding="utf-8")
        self.origin = np.array((0.04, -0.02))
        outer = np.array([(42, 1, self.origin)], dtype=NODE)
        dofs = np.array([(42, 5, 0, 1, .11), (42, 5, 1, 1, .11), (1, 3, 1, 3, .22)], dtype=DOF)
        states = (self.origin + time[:, None]*np.array((3., -4.)))[:, None, :]
        self.reference = states, np.array((0, 0)), np.array((0, 1)), outer
        self.audit = dict(coarse_moving_external_ids=[42, 1], source_moving_external_ids=[84, 1],
                          source_target={}, source_audit={}, source_geometry={}, operation="restriction",
                          geometry_check_source="native_node_mapping")
        (self.compact / "target_audit.json").write_text(json.dumps(self.audit), encoding="utf-8")
        geometry = dict(damping_stop_s=1e-6, drive_start_s=2e-6, drive_ramp_end_s=4e-6, projection_condition=1.75)
        manifest = dict(clock=dict(native_label_cells=17, last_capture_s=float(time[-2]),
                        last_position_s=float(time[-1]), last_complete_training_update_s=3e-6),
                        source_artifacts={}, files={name: common._receipt(self.compact / name) for name in CORE})
        mock_manifest = patch.object(common, "_manifest", return_value=manifest)
        mock_layout = patch.object(common, "_open_reference", return_value=(self.reference, dofs, None,
                            geometry, np.array(((0, 0), (4e-6, 1))), (self.speed, -37.)))
        for mock in (mock_manifest, mock_layout):
            mock.start()
            self.addCleanup(mock.stop)

    def test_signals_on_distinct_physical_clocks(self):
        initial = compact_file_versions(self.compact.parent)
        path = common.refresh_common(self.root, self.speed)
        result = common.open_common(self.root, self.speed)
        self.assertEqual(path, result.manifest_path)
        self.assertEqual(path, common.refresh_common(self.root, self.speed))
        self.assertEqual(compact_file_versions(self.compact.parent), initial)
        clocks = result.clocks
        np.testing.assert_array_equal(result.nominal_impulse, self.force*np.diff(self.edge)[:, None])
        self.assertLess(clocks["nominal_effective_duration_s"][-1], common.BIN)
        self.assertEqual(result.reference_q.shape, (18, 2))
        np.testing.assert_array_equal(result.reference_q[0], [0., 0.])
        np.testing.assert_array_equal(result.reference_v_minus[0], [0., 0.])
        np.testing.assert_allclose(result.reference_v_minus[1:], np.tile([3., -4.], (4, 1)), rtol=0, atol=1e-10)
        np.testing.assert_array_equal(clocks["reference_v_minus_time_s"][1:], clocks["feedback_time_s"][1:]-common.STEP/2)
        np.testing.assert_array_equal(clocks["feedback_time_s"], clocks["native_integration_time_s"][::2])
        self.assertEqual([row["force_channel"] for row in result.receipt["reference_channels"]], [0, 1])
        self.assertEqual(result.receipt["force_channels"][2]["control"], "nominal_only")
        self.assertFalse(result.receipt["events"]["windows"]["obstacle_contact"]["available"])
        extra = sum(file.stat().st_size for file in path.parent.iterdir())
        self.assertEqual(result.receipt["storage_bytes"]["common_companion"], extra)

    def test_publication_race_and_frozen_role(self):
        with ThreadPoolExecutor(max_workers=2) as pool:
            manifests = list(pool.map(lambda _: common.refresh_common(self.root, self.speed, role="holdout"), range(2)))
        self.assertEqual(manifests[0], manifests[1])
        self.assertEqual(common.open_common(self.root, self.speed).receipt["role"], "holdout")
        with self.assertRaisesRegex(ValueError, "split"):
            common.refresh_common(self.root, self.speed, role="train")
        self.assertFalse(list(manifests[0].parent.parent.glob(".w01-common-*")))

    def test_signed_but_incorrect_impulse_fails_physical_audit(self):
        path = common.refresh_common(self.root, self.speed)
        payload = path.parent / "nominal_impulse.npy"
        wrong = np.load(payload, mmap_mode="r+")
        wrong[0, 0] *= 2
        wrong.flush()
        del wrong
        manifest = json.loads(path.read_text(encoding="utf-8"))
        manifest["files"][payload.name] = common._receipt(payload)
        path.write_bytes((json.dumps(manifest, indent=2, ensure_ascii=False, allow_nan=False) + "\n").encode("utf-8"))
        with self.assertRaisesRegex(ValueError, "does not match average force"):
            common.open_common(self.root, self.speed)


if __name__ == "__main__":
    unittest.main()
