"""Check that the W01 projection mesh can be published from static assets alone."""
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import shutil
import tempfile
import unittest
from unittest.mock import patch

from prepare_w01_intercept_targets import LAYOUT_FILES, expansion_target, static_projection_layout
from run_reference_feedback import sha256
from run_w01_speed_references import REPO
from w01_radial_inverse import REFERENCE


class StaticProjectionLayoutTest(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory(dir=REPO)
        self.addCleanup(temporary.cleanup)
        self.case = Path(temporary.name)
        self.deck = self.case / "deck"
        self.deck.mkdir()
        source = REFERENCE / "revisions/c64r2/C64R2_raw_01"
        for name in ("geometry.json", "CONTACT_0000.rad", "otto_gpts.dat"):
            shutil.copyfile(source / name, self.deck / name)

    def test_parallel_publication_without_native_r2_files(self):
        with ThreadPoolExecutor(max_workers=2) as pool:
            tasks = [pool.submit(static_projection_layout, self.case, self.deck) for _ in range(2)]
            first, second = [task.result() for task in tasks]
        self.assertEqual(first, second)
        self.assertEqual({p.name for p in first.iterdir()}, set(LAYOUT_FILES) | {"layout.json"})
        frozen_map = REFERENCE / "revisions/c64r2/C64R2_raw_01/node_mapping.csv"
        self.assertEqual((first / "node_mapping.csv").read_bytes(), frozen_map.read_bytes())

    def test_changed_layout_is_rejected(self):
        original = static_projection_layout(self.case, self.deck)
        with (original / "otto_gpts.dat").open("ab") as stream:
            stream.write(b"\n")
        with self.assertRaisesRegex(ValueError, "changed static C64R2"):
            static_projection_layout(self.case, self.deck)


class ExpansionTargetAccessTest(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory(dir=REPO)
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.selections = self.root / "selections"
        self.selections.mkdir()
        self.manifest = dict(cases={
            "speed_2p16": dict(role="train", speed_m_s=2.16),
            "speed_1p79": dict(role="train", speed_m_s=1.79),
            "speed_1p815": dict(role="test", speed_m_s=1.815),
        }, reused_sources={}, label_end_s=.102, expansion_test_speeds_m_s=[1.815],
            inherited_training_speeds_m_s=[1.7,2.05])
        manifest = self.root / "manifest.json"
        manifest.write_text(json.dumps(self.manifest), encoding="utf-8")
        self.digest = sha256(manifest)

    def call(self, name, frozen=None):
        return expansion_target(self.root, self.manifest, name, "target_projected_025", frozen)

    def test_training_and_development_use_only_released_targets(self):
        with patch("extended_speed_pipeline.source_paths", return_value={}) as source, \
                patch("extended_speed_pipeline.exact_target", return_value=("target", {})):
            with self.assertRaisesRegex(ValueError, "training selection"):
                self.call("speed_2p16")
            with self.assertRaisesRegex(ValueError, "bracketed"):
                self.call("speed_1p79")
            source.assert_not_called()
            (self.selections / "batch_001.json").write_text(json.dumps({
                "manifest_sha256": self.digest, "selected": [{"speed_m_s": 2.16}]}), encoding="utf-8")
            self.assertEqual(self.call("speed_2p16"), "target")
            (self.selections / "batch_001_labels.json").write_text(json.dumps({
                "manifest_sha256": self.digest, "audited_labels": {"speed_2p16": "receipt"}}), encoding="utf-8")
            self.assertEqual(self.call("speed_1p79"), "target")

    def test_final_holdout_waits_for_selection_and_verified_exports(self):
        frozen = self.root / "shared_fit.json"
        frozen.write_text("{}", encoding="utf-8")
        with patch("extended_speed_pipeline.source_paths", return_value={}) as source:
            with self.assertRaisesRegex(ValueError, "selected final training"):
                self.call("speed_1p815", frozen)
            (self.selections / "training_stop.json").write_text(json.dumps({
                "best_revision": 2, "final_training_speeds_m_s": [1.7,2.05,2.16]}), encoding="utf-8")
            with self.assertRaises((KeyError, ValueError)):
                self.call("speed_1p815", frozen)
            source.assert_not_called()
            with patch("extended_speed_pipeline.verify_frozen_exports") as verified, \
                    patch("extended_speed_pipeline.scoring_target", return_value="score"):
                self.assertEqual(self.call("speed_1p815", frozen), "score")
                verified.assert_called_once_with(frozen, [1.7,2.05,2.16], [1.815])


if __name__ == "__main__":
    unittest.main()
