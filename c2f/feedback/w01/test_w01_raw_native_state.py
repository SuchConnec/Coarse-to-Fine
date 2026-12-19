"""Exercise future-only raw-state admission and the special C64R1 component ordering."""
import json
import os
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

import w01_raw_native_state as state


class NativeStateTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(dir=Path(__file__).resolve().parent / "runs")
        self.addCleanup(self.temp.cleanup)
        self.path = Path(self.temp.name).resolve()

    def save(self, relative, value):
        path = self.path / relative
        path.parent.mkdir(exist_ok=True, parents=True)
        path.write_text(json.dumps(value))

    def test_elapsed_uses_final_engine_total(self):
        from verify_w01_raw_native_state import elapsed
        (self.path / "engine.log").write_text("ELAPSED TIME = 5.69 s\nother stage\n ELAPSED TIME = 328.52 s\n")
        self.assertEqual(elapsed(self.path),328.52)

    def test_only_new_selected_free_coarse_training(self):
        self.save("manifest.json", dict(schema="w01-extended-speed-cohort-v1", grid="C64R1", candidate_training_speeds_m_s=[1.7,1.73,1.74,1.79],
            inherited_training_speeds_m_s=[1.85], development_speeds_m_s=[1.925], expansion_test_speeds_m_s=[1.715]))
        self.save("selections/adaptive_policy.json", dict(validation_plan=dict(development_speeds_m_s=[1.79])))
        def selection(speeds):
            return dict(schema="w01-extended-reference-acquisition-v1", selected=[dict(speed_m_s=s) for s in speeds])
        self.save("selections/batch_001.json", selection([1.73]))
        self.save("selections/batch_002.json", selection([1.74,1.79]))
        with patch.object(state, "EXPANSION", self.path), patch.object(state, "F_DRIVE", self.path.parent):
            state.publish_policy(self.path)
            for speed in [1.7,1.73,1.79,1.85,1.715,1.925]:
                self.assertFalse(state.eligible(self.path,SimpleNamespace(speed=speed,role="train",asset="coarse_r1")))
            self.assertTrue(state.eligible(self.path,SimpleNamespace(speed=1.74,role="train",asset="coarse_r1")))
            for role, asset in [("train","fine_f2"),("test","coarse_r1"),("train","coarse_r2")]:
                self.assertFalse(state.eligible(self.path,SimpleNamespace(speed=1.74,role=role,asset=asset)))
            self.assertFalse(state.eligible(self.path / "other",SimpleNamespace(speed=1.74,role="train",asset="coarse_r1")))

    def test_new_cohorts_capture_first_selection_on_f_only(self):
        manifest = dict(schema="w01-extended-speed-cohort-v1", grid="C64R1",
                        candidate_training_speeds_m_s=[1.73, 1.74], inherited_training_speeds_m_s=[1.85],
                        development_speeds_m_s=[1.925], expansion_test_speeds_m_s=[1.715])
        self.save("manifest.json", manifest)
        self.save("selections/adaptive_policy.json", dict(validation_plan=dict(development_speeds_m_s=[1.79])))
        self.save("selections/batch_001.json", dict(schema="w01-extended-reference-acquisition-v1",
                                                  selected=[dict(speed_m_s=1.73)]))
        job = SimpleNamespace(speed=1.73, role="train", asset="coarse_r1")
        self.assertIsNone(state.publish_policy(self.path))
        with patch.object(state, "F_DRIVE", self.path.parent):
            self.assertFalse(state.eligible(self.path, job))
            policy = state.publish_policy(self.path)
            original = policy.read_bytes()
            self.assertEqual(state.publish_policy(self.path), policy)
            self.assertEqual(policy.read_bytes(), original)
            self.assertEqual(state.read(policy)["exclude_preexisting_batches"], [])
            self.assertTrue(state.eligible(self.path, job))
            for speed in [1.74, 1.79, 1.85, 1.925, 1.715]:
                self.assertFalse(state.eligible(self.path, SimpleNamespace(speed=speed,role="train",asset="coarse_r1")))
            self.save("manifest.json", dict(manifest, new_training_budget=5))
            with self.assertRaisesRegex(ValueError, "policy and W01 manifest disagree"):
                state.eligible(self.path, job)
            with self.assertRaisesRegex(ValueError, "conflicts with the staged"):
                state.publish_policy(self.path)
            self.assertEqual(policy.read_bytes(), original)
            policy.unlink()
            self.save(".w01_extended_stage.json", dict(schema=manifest["schema"]))
            with self.assertRaisesRegex(ValueError, "requires its native state policy"):
                state.eligible(self.path, job)
            self.save("manifest.json", dict(manifest, grid="C64R2"))
            self.assertIsNone(state.publish_policy(self.path))
            self.assertFalse(state.eligible(self.path, job))

    def test_native_mapping_complete_clock_and_every_fourth_legacy_frame(self):
        g = dict(level="C64R1", nodes=339, dt_cap_s=state.STEP, drive_speed_mps=1.73, angular_elements=64, radial_elements=1,
                 wheel_nodes=list(range(1,129)), selected_nodes=list(range(1,130)), hub_id=129)
        self.save("geometry.json", g)
        axes = state.axes(g)
        with (self.path / "node_mapping.csv").open("w") as f:
            f.write("external_id,internal_id,mass,x,y\n")
            for n in range(1,130):
                f.write(f"{n},{n},1,{n},{-n}\n")
        with (self.path / state.NAME).open("wb") as native, (self.path / "selected_states.bin").open("wb") as obs:
            native.write(state.PREFIX.pack(b"W01RAW1\0",1,129,state.STEP))
            for n,k in axes:
                native.write(state.AXIS.pack(n,k,n if k == 0 else -n))
            for cycle in range(9):
                t = cycle * state.STEP
                all_states = np.array([[n+t, -n-t, n*t, -n*t] for n in g["selected_nodes"]], dtype="<f8")
                native.write(state.TIME.pack(cycle,t))
                for offset in (0,2):
                    native.write(np.array([all_states[n-1,k+offset] for n,k in axes],dtype="<f8").tobytes())
                if cycle%4 == 0:
                    obs.write(np.array([t],dtype="<f8").tobytes()+all_states.tobytes())
        check = state.verify(self.path,9)
        self.assertEqual(check["original_observer_frames_checked"],3)
        mapped = state.open_native_state(self.path/state.NAME)
        self.assertEqual(mapped["records"]["q"].shape,(9,129))
        np.testing.assert_array_equal(mapped["records"][0]["q"]-mapped["q0"],np.zeros(129))
        del mapped
        with (self.path / state.NAME).open("r+b") as f:
            f.seek(-1,os.SEEK_END)
            f.write(b"\x7f")
        with self.assertRaisesRegex(ValueError, "velocity differs"):
            state.verify(self.path,9)


if __name__ == "__main__":
    unittest.main(verbosity=2)
