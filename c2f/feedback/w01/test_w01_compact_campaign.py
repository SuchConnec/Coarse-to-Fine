"""Check compact publication, historical recovery and guarded campaign outcomes without native solves."""

from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

import compact_w01_donor as compact
import extended_speed_pipeline as pipeline
import stage_w01_extended_speed as stage
import test_extended_speed_campaign as campaign_tests
from prepare_target_native_v02_buffered import ProjectionDepthExceeded


def save(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value), encoding="utf-8")


class CompactCampaignTest(unittest.TestCase):
    def setUp(self):
        tmp = Path(__file__).resolve().parents[1] / "tmp"
        tmp.mkdir(exist_ok=True)
        scratch = TemporaryDirectory(prefix="w01_compact_campaign_", dir=tmp)
        self.addCleanup(scratch.cleanup)
        self.root = Path(scratch.name)

    def test_interrupted_hard_link_alias_and_catalog_updates(self):
        archive = self.root / "catalog"
        for speed in (1.85, 1.9):
            packed = compact.compact_case_dir(archive, speed)
            packed.mkdir(parents=True)
            source = {k: {"sha256": k} for k in ("target", "labels", "bins")}
            for name in compact.PAYLOADS:
                (packed / name).write_bytes(name.encode())
            save(packed / "manifest.json", dict(schema=compact.SCHEMA, grid="C64R1", speed_m_s=speed,
                clock={"last_complete_training_update_s": .095999}, source_artifacts=source))
            case = self.root / "other" / packed.parent.name
            pending = case / ".compact-bind.pending"
            pending.mkdir(parents=True)
            (pending / "outer_xy.npy").hardlink_to(packed / "outer_xy.npy")
            donor = SimpleNamespace(last_time_s=.095999, provenance={"artifacts": source})
            with patch.object(stage, "read_compact_donor", return_value=donor):
                marker = stage.attach_compact(case, archive, speed, expected={"target_sha256": "target"})
                self.assertTrue(marker.samefile(packed / "manifest.json"))
                self.assertEqual(stage.attach_compact(case, archive, speed), marker)
                with self.assertRaisesRegex(ValueError, "horizon"):
                    stage.attach_compact(case, archive, speed, required_end=.102)
            self.assertTrue((case / compact.FOLDER / "outer_xy.npy").samefile(packed / "outer_xy.npy"))
        with ThreadPoolExecutor(max_workers=2) as executor:
            results = list(executor.map(stage.refresh_compact_catalog, [archive, archive]))
        self.assertEqual(results[0], results[1])
        self.assertEqual(stage.read(results[0])["training_speeds_m_s"], [1.85, 1.9])

    def test_check_inherited_after_original_training_inputs_are_reclaimed(self):
        archive, speed = self.root / "catalog", 1.85
        packed = compact.compact_case_dir(archive, speed)
        save(packed / "target_audit.json", dict(passed=True, speed_m_s=speed, sha256="target", last_capture_tt_s=.096))
        save(packed / "independent_audit.json", dict(passed=True, grid="C64R1", speed_m_s=speed,
            target={"sha256": "target"}, labels={"sha256": "labels"}))
        save(packed / "labels.json", dict(avg2us=dict(coverage_end_s=.096000125, interval_table={"sha256": "bins"},
              target_sha256="target", source_sha256="labels")))
        old = self.root / "previous" / "cases" / "speed_1p85"
        with patch.object(stage, "check_source_geometry"):
            receipt = stage.check_inherited(old, speed, .092, {}, archive)
            self.assertEqual(receipt["target_sha256"], "target")
            self.assertEqual(receipt["source"], str(old))
            self.assertFalse(old.exists())

    def test_projection_rejection_persists_and_other_failures_propagate(self):
        case, speed, horizon = self.root / "case", 2.17, .102
        paths = {key: self.root / key for key in ("fine_f2", "coarse_r1", "projection_layout")}
        save(paths["projection_layout"] / "layout.json", {"schema": "test-layout"})
        audit = case / "window_source_audit.json"
        save(audit, dict(passed=True, speed_m_s=speed, label_horizon_s=horizon))
        evidence = dict(bound_m=.0001609704, limit_m=.00016, closure_m=2e-22, shared_velocity_error_m_s=5.8e-15,
            corner_lower_bound_m2=2e-5, native_frames=408002, projected_bytes=3807484368,
            projected_sha256="a"*64, source_audit_sha256=pipeline.sha256(audit))
        with patch.object(pipeline, "build", side_effect=ValueError("clock mismatch")):
            with self.assertRaisesRegex(ValueError, "clock mismatch"):
                pipeline.exact_target(case, speed, horizon, paths)
        self.assertFalse((case / "projection_skip.json").exists())
        with patch.object(pipeline, "build", side_effect=ProjectionDepthExceeded(evidence)) as build:
            for _ in range(2):
                with self.assertRaises(pipeline.ProjectionSkip) as exc:
                    pipeline.exact_target(case, speed, horizon, paths)
                self.assertEqual(exc.exception.evidence["depth_m"], evidence["bound_m"])
            self.assertEqual(build.call_count, 1)
        with self.assertRaisesRegex(ValueError, "Invalid saved"):
            pipeline.exact_target(case, speed, horizon, dict(paths, fine_f2=self.root / "changed"))

    def test_projection_sources_use_two_accepted_runs_and_static_deck(self):
        name, speed = "speed_2p16", 2.16
        case = self.root / "cases" / name
        decks = {}
        for mesh, level in (("coarse_r1", "C64R1"), ("coarse_r2", "C64R2"), ("fine_f2", "F2")):
            deck = case / mesh
            geometry = dict(level=level, drive_speed_mps=speed, dt_cap_s=pipeline.RAW_STEP_S)
            save(deck / "geometry.json", geometry)
            if mesh == "coarse_r2":
                for member in ("CONTACT_0000.rad", "otto_gpts.dat"):
                    (deck / member).write_text(member)
                hashes = {f: pipeline.sha256(deck / f) for f in ("geometry.json", "CONTACT_0000.rad", "otto_gpts.dat")}
            else:
                hashes = {"deck": mesh}
                attempt = deck / "attempts/1"
                save(attempt / "geometry.json", geometry)
                (attempt / "exit_code.txt").write_text("0")
                save(deck / "raw_status.json", dict(state="complete", accepted_path="attempts/1",
                     clock={"normal_termination": True}, input_sha256=hashes))
            decks[mesh] = dict(path=str(deck), sha256=hashes)
        manifest = dict(cases={name: dict(speed_m_s=speed, decks=decks)}, reused_sources={})
        with patch('prepare_w01_intercept_targets.static_projection_layout', return_value=case/'layout') as static:
            paths = pipeline.source_paths(self.root, manifest, name)
            static.assert_called_once_with(case, case/'coarse_r2')
            self.assertEqual(set(paths), {'fine_f2', 'coarse_r1', 'projection_layout'})
            self.assertEqual(paths['coarse_r1'], case/'coarse_r1/attempts/1')
            (case/'coarse_r2/otto_gpts.dat').write_text('changed')
            with self.assertRaisesRegex(ValueError, 'Static projection input changed'):
                pipeline.source_paths(self.root, manifest, name)

    def test_reserved_speeds_cannot_be_published(self):
        for speed in (1.79, 2.11, 1.715):
            name = stage.speed_case(speed)
            manifest = dict(compact_training_root=str(self.root), cases={name: {"role": "train", "speed_m_s": speed}},
                expansion_test_speeds_m_s=[1.715], inherited_reserved_speeds_m_s=[], candidate_training_speeds_m_s=[speed])
            with self.assertRaisesRegex(ValueError, "development"):
                pipeline.catalog_training_donor(self.root, manifest, name, publish=True)
        self.assertFalse((self.root / "cases").exists())

    def test_partial_batch_recovery_skips_native_and_handles_one_rejected_projection(self):
        fixture = campaign_tests.AdaptiveCampaignTest()
        fixture.setUp()
        self.addCleanup(fixture.doCleanups)
        recovered = stage.speed_case(1.73)
        refused = stage.speed_case(2.17)
        catalog = {recovered: fixture.data / recovered / "compact_r1/manifest.json"}

        def reuse(data, manifest, name, *, publish=False):
            return catalog.get(name)

        def label(data, manifest, name, logs, cpu):
            if name == refused:
                raise pipeline.ProjectionSkip(dict(receipt="rejected", depth_m=.00017, guard_m=.00016))
            result = fixture.label(data, manifest, name, logs, cpu)
            catalog[name] = result
            return result

        def run():
            campaign_tests.supervisor.campaign(fixture.data, fixture.watch, fixture.previous,
                fixture.root / "previous_results", fixture.root / "auxiliary", compact_root=self.root)

        with fixture.base_patches(fixture.gate([("continue", 2.), ("stop", .5)])), \
                patch.object(pipeline, "catalog_training_donor", side_effect=reuse), \
                patch.object(pipeline, "label_case", side_effect=label):
            run()
            runs = [e for e in fixture.events if e[:2] == ("raw", "batch_001")]
            self.assertEqual(len(runs), 1)
            self.assertNotIn(1.73, runs[0][2])
            batch = stage.read(fixture.data / "selections/batch_001_labels.json")
            self.assertIn(recovered, batch["audited_labels"])
            self.assertNotIn(refused, batch["audited_labels"])
            self.assertIn(refused, batch["skipped"])
            fixture.events.clear()
            run()
            self.assertFalse(any(e[0] == "label" or e[:2] == ("raw", "batch_001") for e in fixture.events))

    def test_final_replays_require_both_lanes_and_preserve_explicit_summary(self):
        model = self.root / "shared_fit.json"
        save(model, {})
        calls = []
        def lane_result(manifest, name, output, models, frozen, cpu, lane, paths, target):
            calls.append((lane, target))
            return dict(lanes={lane: dict(completed_90ms=lane == pipeline.LANE, windows={"whole": {}},
                native={"returncode": 0 if lane == pipeline.LANE else 88})}, obstacle_phase_coverage={},
                rms_reduction_vs_raw_percent={})
        with patch.object(pipeline, "freeze_model", return_value=model), patch.object(pipeline, "source_paths"), \
                patch.object(pipeline, "scoring_target", return_value="same target") as target, \
                patch.object(pipeline, "validate_lane", side_effect=lane_result):
            result = pipeline.fit_and_validate(self.root, {"expansion_test_speeds_m_s": [1.715]}, [], self.root, 2)
        self.assertEqual(target.call_count, 1)
        self.assertEqual(calls, [(key, "same target") for key in pipeline.SCORE_FILES])
        case = result["cases"]["speed_1p715"]
        self.assertTrue(case["completed_90ms"])
        self.assertFalse(case["both_completed_90ms"])
        self.assertFalse(result["completed_all"])
        self.assertEqual(set(case["lanes"]), set(pipeline.SCORE_FILES))

    def test_ram_support_blocks_and_gp_queries_are_bitwise_identical(self):
        from conditional_phase_gp_streamed import fit_phase_gp_streamed
        from fit_w01_grid_conditional_force_gp import Donor, cached_training, streamed_training
        from run_contact_stability_bound import DOF, NODE

        rng = np.random.default_rng(341925)
        speeds = [1.85, 1.95, 2.05]
        dofs = np.zeros(129, dtype=DOF)
        dofs["role"], dofs["mass"] = np.r_[np.ones(128), 3], np.linspace(.11, .17, 129)
        nodes = np.zeros(64, dtype=NODE)
        nodes["q0"] = rng.standard_normal((64, 2))
        slots, axes = np.repeat(np.arange(64), 2), np.tile([0, 1], 64)
        clock = SimpleNamespace(map=lambda phase, canonical, speed: phase*(canonical/speed))
        phase = 1.e-6*np.arange(1100)
        donors = [Donor(speed, dofs, nodes, (rng.standard_normal((5200, 64, 2)), slots, axes, nodes),
                       rng.standard_normal((640, 129)), .00127, np.eye(2), (speed, -speed), {}) for speed in speeds]
        args = donors, phase, clock, 1.95, (-8234., -1.3)
        available = SimpleNamespace(virtual_memory=lambda: SimpleNamespace(available=55 << 30))
        with patch.dict("sys.modules", psutil=available):
            (cached, width, *_), info = cached_training(*args)
        self.assertTrue(info["used"])
        self.assertEqual(width, 385)
        original, _, *_ = streamed_training(*args)
        for indices in (np.array([0, 1023, 1024, 1099, 46]), np.arange(0, 77, 3)):
            result = cached(indices)
            self.assertTrue(result.flags.c_contiguous)
            self.assertTrue(np.array_equal(original(indices).view("u8"), result.view("u8")))
        queries = [(1.925, phase[:-3]+.2e-6), (1.925, phase[:-3]+.7e-6)]
        forecasts = [fit_phase_gp_streamed(phase, speeds, width, reader, block_size=128,
                      overlap=12, max_support=50).predict_many(queries) for reader in (cached, original)]
        self.assertTrue(all(np.array_equal(a.view("u8"), b.view("u8")) for a, b in zip(*forecasts)))
        unavailable = SimpleNamespace(virtual_memory=lambda: SimpleNamespace(available=1 << 30))
        with patch.dict("sys.modules", psutil=unavailable):
            (_, _, *_), fallback = cached_training(*args)
        self.assertEqual(fallback["fallback"], "insufficient_available_memory")


if __name__ == "__main__":
    unittest.main()
