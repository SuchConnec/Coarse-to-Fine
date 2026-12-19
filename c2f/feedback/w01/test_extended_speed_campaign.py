"""Exercise adaptive campaign recovery without native solves or F-drive writes."""

from contextlib import ExitStack
import hashlib
import json
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import extended_speed_acquisition
import extended_speed_pipeline
import run_w01_extended_speed as supervisor
import run_w01_raw_campaign as scheduler
from run_w01_intercept_cohort import raw_attempts
import stage_w01_extended_speed


class AdaptiveCampaignTest(unittest.TestCase):
    def setUp(self):
        temporary_root = Path(__file__).resolve().parents[1] / "tmp"
        temporary_root.mkdir(exist_ok=True)
        self.temporary = TemporaryDirectory(prefix="w01_campaign_test_", dir=temporary_root)
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)
        self.data, self.watch, self.previous = (self.root / name for name in ("data", "watch", "previous"))
        for path in (self.data, self.watch, self.previous, self.data / "selections"):
            path.mkdir(exist_ok=True)
        self.seeds = [1.85, 1.90, 1.95, 2.00, 2.05]
        self.first = [1.70, 2.20, 2.17, 1.73]
        self.later = [1.76, 1.82, 2.08, 2.14, 1.75, 1.81, 2.09, 2.15]
        self.manifest = {
            "inherited_training_speeds_m_s": self.seeds,
            "candidate_training_speeds_m_s": sorted(self.first + self.later + [1.79, 2.11]),
            "new_training_budget": 14,
            "expansion_test_speeds_m_s": [1.715, 2.185],
            "cases": {},
        }
        for speed in self.manifest["candidate_training_speeds_m_s"]:
            self.manifest["cases"][supervisor.case_name(speed)] = {"speed_m_s": speed, "role": "train"}
        self.write(self.data / "manifest.json", self.manifest)
        self.write(self.previous / "manifest.json", {"development_speeds_m_s": [1.925], "test_speeds_m_s": [1.875]})
        self.digest = hashlib.sha256((self.data / "manifest.json").read_bytes()).hexdigest()
        self.first_receipt = {
            "manifest_sha256": self.digest,
            "revision": 1,
            "observed_before_batch": self.seeds,
            "eligible_before_batch": self.manifest["candidate_training_speeds_m_s"],
            "selected": [{"speed_m_s": speed} for speed in self.first],
        }
        self.write(self.data / "selections/batch_001.json", self.first_receipt)
        self.original_first_bytes = (self.data / "selections/batch_001.json").read_bytes()
        self.events = []

    @staticmethod
    def write(path, value):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(value), encoding="utf-8")

    def label(self, data, manifest, case, logs, cpu):
        path = data / "cases" / case / "labels_r1/independent_audit.json"
        self.write(path, {"passed": True})
        self.events.append(("label", case))
        return path

    def raw(self, data, manifest, speeds, name, publish, on_ready=None):
        self.events.append(("raw", name, tuple(speeds)))
        if name == "validation":
            self.assertIn("freeze", [event[0] for event in self.events])
        if on_ready:
            on_ready([supervisor.case_name(speed) for speed in speeds])
        return {}

    def test_direct_scheduler_launch_defaults_to_r1_and_f2_for_extension_only(self):
        manifest = self.data / "manifest.json"
        self.write(manifest, {"schema": "w01-extended-speed-cohort-v1"})
        argv = ["raw_campaign", "launch", "--dataset-root", str(self.data), "--scratch-root", str(self.root)]
        with ExitStack() as stack:
            stack.enter_context(patch.object(sys, "argv", argv))
            if os.name == "nt":
                run = stack.enter_context(patch.object(scheduler.subprocess, "run", return_value=SimpleNamespace(returncode=0)))
                self.assertEqual(scheduler.main(), 0)
                command = run.call_args.args[0]
                observed = [command[i+1] for i, item in enumerate(command) if item == "--mesh"]
                self.assertEqual(observed, ["coarse_r1", "fine_f2"])
            else:
                jobs = {mesh: SimpleNamespace(case="one", asset=mesh) for mesh in scheduler.ASSETS}
                stack.enter_context(patch.object(scheduler, "manifest_jobs", return_value=jobs))
                run = stack.enter_context(patch.object(scheduler, "launch", return_value=0))
                self.assertEqual(scheduler.main(), 0)
                self.assertEqual(set(run.call_args.args[-1]), {"coarse_r1", "fine_f2"})
        for stage in ("launch", "worker"):
            with self.assertRaisesRegex(ValueError, "coarse_r1 and fine_f2"):
                scheduler.dispatch_meshes(stage, manifest, ["coarse_r2"])
            self.assertEqual(scheduler.dispatch_meshes(stage, manifest, ["fine_f2"]), ["fine_f2"])
        for stage in ("plan", "status"):
            self.assertEqual(scheduler.dispatch_meshes(stage, manifest, []), [])
            self.assertEqual(scheduler.dispatch_meshes(stage, manifest, ["coarse_r2"]), ["coarse_r2"])
        self.write(manifest, {"schema": "previous-campaign"})
        self.assertEqual(scheduler.dispatch_meshes("launch", manifest, []), [])
        self.assertEqual(scheduler.dispatch_meshes("worker", manifest, ["coarse_r2"]), ["coarse_r2"])

    def test_native_dispatch_wait_and_sources_use_the_two_requested_meshes(self):
        cases = ["speed_1p70", "speed_1p9375"]
        local = {cases[0]: ("coarse_r1", "coarse_r2", "fine_f2"), cases[1]: ("coarse_r1",)}
        manifest = {"reused_sources": {}, "reused_raw_assets": {cases[1]: {"fine_f2": "existing/F2"}},
                    "cases": {name: {"decks": {mesh: {"path": f"cases/{name}/{mesh}"} for mesh in meshes}}
                              for name, meshes in local.items()}}
        (self.data / "logs").mkdir()
        for name, meshes in local.items():
            for mesh in meshes:
                (self.data / "cases" / name / mesh).mkdir(parents=True)
        # The original manifest still lists an R2 run, including the possibility of an old failed attempt.
        self.write(self.data / "cases" / cases[0] / "coarse_r2/raw_status.json", {"state": "failed"})
        completed = {"state": "complete", "clock": {"normal_termination": True}, "accepted_path": "."}
        def dispatch(args, **kwargs):
            self.assertEqual([args[i + 1] for i, value in enumerate(args) if value == "--mesh"],
                             ["coarse_r1", "fine_f2"])
            self.assertEqual([args[i + 1] for i, value in enumerate(args) if value == "--case"], cases)
            for name in cases:
                for mesh in ("coarse_r1", "fine_f2"):
                    folder = self.data / "cases" / name / mesh
                    if folder.is_dir():
                        self.write(folder / "raw_status.json", completed)
                        (folder / "exit_code.txt").write_text("0", encoding="ascii")
            return Mock()
        ready = []
        with patch.object(supervisor.subprocess, "Popen", side_effect=dispatch) as launch, \
                patch.object(supervisor, "POLL", 0):
            self.assertEqual(supervisor.run_raw(self.data, manifest, [1.7, 1.9375], "test", Mock(), ready.extend), {})
        launch.assert_called_once()
        self.assertEqual(ready, cases)
        self.assertEqual(set(raw_attempts(self.data, manifest, cases[0], supervisor.R1_RAW_MESHES)),
                         {"coarse_r1", "fine_f2"})
        self.assertEqual(set(raw_attempts(self.data, manifest, cases[1], supervisor.R1_RAW_MESHES)), {"coarse_r1"})
        with self.assertRaisesRegex(RuntimeError, "coarse_r2"):
            raw_attempts(self.data, manifest, cases[0])
        del manifest["reused_raw_assets"][cases[1]]["fine_f2"]
        with self.assertRaisesRegex(ValueError, "fine_f2"):
            supervisor.raw_progress(self.data, manifest, [cases[1]])

    def propose(self, data, manifest, observed, eligible, count, **kwargs):
        self.events.append(("select", tuple(observed)))
        selected = [speed for speed in self.later if speed in eligible][:count]
        self.assertEqual(len(selected), count)
        return {"selected": [{"speed_m_s": speed} for speed in selected]}

    def freeze(self, data, manifest, observed, results):
        self.events.append(("freeze", tuple(observed)))
        path = results / "models/shared_fit.json"
        self.write(path, {"training_speeds_m_s": observed})
        return path

    def test_freeze_requests_memory_gated_rows_with_one_blas_thread(self):
        from threadpoolctl import threadpool_info, threadpool_limits

        tests = self.manifest["expansion_test_speeds_m_s"]
        training = sorted(self.seeds + self.first)
        self.manifest.update(grid="C64R1", inherited_reserved_speeds_m_s=[])
        for speed in self.seeds + tests:
            self.manifest["cases"][supervisor.case_name(speed)] = {"role": "test" if speed in tests else "train"}
        output = self.data / "results"
        def threads():
            return [lib["num_threads"] for lib in threadpool_info() if lib["user_api"] == "blas"]

        def export(data, folder, grid, artifacts, training, heldout, *args, **kwargs):
            self.assertEqual(set(threads()), {1})
            self.assertEqual(kwargs, {"streamed": True, "cache_training_rows": True})
            cases = {}
            for speed in heldout:
                case = supervisor.case_name(speed)
                members = {}
                path = folder / case / "models"
                self.write(path / "fit_receipt.json", {})
                for name in ["w01_nominal_gp", *extended_speed_pipeline.SCORE_FILES]:
                    model = path / (name + ".bin")
                    model.write_bytes(name.encode("ascii"))
                    members[name] = {"sha256": extended_speed_pipeline.sha256(model)}
                cases[case] = dict(nominal_model=members.pop("w01_nominal_gp"), members=members,
                                   fit_receipt_sha256=extended_speed_pipeline.sha256(path / "fit_receipt.json"))
            self.write(folder / "shared_fit.json", dict(schema="w01_grid_shared_conditional_gp_v1", grid=grid,
                training_speeds_m_s=training, heldout_speeds_m_s=heldout, heldout_data_opened=False, cases=cases))

        with threadpool_limits(limits=2, user_api="blas"), patch.object(extended_speed_pipeline, "fit", side_effect=export) as fit:
            before = threads()
            path = extended_speed_pipeline.freeze_model(self.data, self.manifest, training, output)
            self.assertEqual(threads(), before)
            self.assertEqual(extended_speed_pipeline.freeze_model(self.data, self.manifest, training, output), path)
            fit.assert_called_once()

    def validate(self, data, manifest, observed, results, cpu, **kwargs):
        self.events.append(("validate", tuple(observed)))
        return {"phase": "complete", "errors": {}}

    def base_patches(self, gate):
        stack = ExitStack()
        fake_validation = SimpleNamespace(
            make_plan=Mock(return_value={"development_speeds_m_s": [1.79, 2.11]}),
            evaluate=gate,
        )
        stack.enter_context(patch.dict(sys.modules, {"extended_speed_validation": fake_validation}))
        stack.enter_context(patch.dict(os.environ))
        stack.enter_context(patch.object(supervisor, "predecessor", return_value=(True, {})))
        stack.enter_context(patch.object(supervisor, "close_finished_raw_queue"))
        stack.enter_context(patch.object(stage_w01_extended_speed, "stage", return_value=self.manifest))
        stack.enter_context(patch.object(extended_speed_acquisition, "propose", side_effect=self.propose))
        stack.enter_context(patch.object(extended_speed_pipeline, "label_case", side_effect=self.label))
        stack.enter_context(patch.object(extended_speed_pipeline, "freeze_model", side_effect=self.freeze))
        stack.enter_context(patch.object(extended_speed_pipeline, "fit_and_validate", side_effect=self.validate))
        stack.enter_context(patch.object(supervisor, "run_raw", side_effect=self.raw))
        stack.enter_context(patch.object(supervisor, "prepare_development", return_value={}))
        stack.enter_context(patch.object(supervisor, "POLL", .001))
        return stack

    def run_campaign(self):
        supervisor.campaign(self.data, self.watch, self.previous, self.root / "previous_results", self.root / "auxiliary")
        self.assertEqual((self.data / "selections/batch_001.json").read_bytes(), self.original_first_bytes)
        return json.loads((self.watch / "status.json").read_text(encoding="utf-8"))

    def gate(self, decisions):
        outcomes = iter(decisions)

        def evaluate(data, manifest, observed, plan, previous=None, *, attempted_count=0, coverage_ready=False):
            decision, error = next(outcomes)
            self.events.append(("gate", attempted_count, coverage_ready))
            self.assertTrue(set(plan["development_speeds_m_s"]).isdisjoint(observed))
            return {"decision": decision, "reason": "mock_accuracy" if decision == "stop" else "mock_continue",
                    "worst_normalized_error": error}

        return Mock(side_effect=evaluate)

    def test_coverage_precedes_early_stop_and_resume_reuses_gates(self):
        gate = self.gate([("stop", .8), ("stop", .6)])
        with self.base_patches(gate):
            result = self.run_campaign()
        self.assertEqual(result["phase"], "complete")
        self.assertEqual(result["selected_new_training"], 8)
        self.assertEqual(result["selection"]["best_revision"], 2)
        self.assertEqual([event[2] for event in self.events if event[0] == "gate"], [False, True])
        self.assertLess([e[0] for e in self.events].index("gate"), [e[0] for e in self.events].index("freeze"))
        self.assertEqual(gate.call_count, 2)

        self.events.clear()
        forbidden_gate = Mock(side_effect=AssertionError("A saved gate must be reused on resume"))
        with self.base_patches(forbidden_gate):
            resumed = self.run_campaign()
        self.assertEqual(resumed["selection"], result["selection"])
        self.assertFalse(forbidden_gate.called)
        self.assertFalse(any(event[0] in ("label", "select") for event in self.events))
        self.assertEqual([event[1] for event in self.events if event[0] == "raw"], ["validation"])

    def test_later_worse_gate_freezes_the_best_covered_model(self):
        gate = self.gate([("continue", 2.), ("continue", 1.), ("stop", 1.2)])
        with self.base_patches(gate):
            result = self.run_campaign()
        self.assertEqual(result["selected_new_training"], 12)
        self.assertEqual(result["selection"]["best_revision"], 2)
        self.assertEqual(result["training_count"], len(self.seeds) + 8)
        self.assertEqual(result["new_training_labels"], 12)
        self.assertTrue(set(self.later[4:]).isdisjoint(result["selection"]["final_training_speeds_m_s"]))

    def test_missing_development_reference_does_not_release_final_tests(self):
        gate = Mock(side_effect=AssertionError("Unavailable development data cannot be scored"))
        with self.base_patches(gate):
            with patch.object(supervisor, "prepare_development", return_value={"speed_1p79": {"guard": True}}):
                result = self.run_campaign()
        self.assertEqual(result["phase"], "acquisition_stopped_without_validated_model")
        self.assertFalse(any(event[0] in ("freeze", "validate") for event in self.events))
        self.assertFalse(any(event[0] == "raw" and event[1] == "validation" for event in self.events))

    def test_skipped_training_attempts_count_toward_the_budget(self):
        def raw_with_skips(data, manifest, speeds, name, publish, on_ready=None):
            if name != "batch_003":
                return self.raw(data, manifest, speeds, name, publish, on_ready)
            self.events.append(("raw", name, tuple(speeds)))
            skipped = {supervisor.case_name(speeds[-1]): {"guard_m": .008}}
            if on_ready:
                on_ready([supervisor.case_name(speed) for speed in speeds[:-1]])
            return skipped

        gate = self.gate([("continue", 2.), ("continue", 1.), ("continue", 1.2)])
        with self.base_patches(gate):
            with patch.object(supervisor, "run_raw", side_effect=raw_with_skips):
                result = self.run_campaign()
        self.assertEqual(result["selection"]["stop_reason"], "adaptive_speed_limit")
        self.assertEqual(result["selected_new_training"], 12)
        self.assertEqual(result["new_training_labels"], 11)
        self.assertEqual(result["selection"]["adaptive_speed_limit"], 14)
        self.assertEqual(result["selection"]["best_revision"], 2)
        self.assertNotIn("batch_004", [event[1] for event in self.events if event[0] == "raw"])

    def test_changed_gate_history_is_rejected_before_final_release(self):
        with self.base_patches(self.gate([("stop", .8), ("stop", .6)])):
            self.run_campaign()
        path = self.data / "selections/batch_001_validation.json"
        invalid = json.loads(path.read_text(encoding="utf-8"))
        invalid["inputs"]["attempted_training_count"] = 99
        self.write(path, invalid)
        self.events.clear()
        with self.base_patches(Mock()):
            with self.assertRaisesRegex(ValueError, "different training history"):
                self.run_campaign()
        self.assertFalse(any(event[0] in ("freeze", "validate") for event in self.events))


if __name__ == "__main__":
    unittest.main()
