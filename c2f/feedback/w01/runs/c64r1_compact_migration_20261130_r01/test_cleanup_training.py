"""Exercise journal recovery and NTFS hard-link checks using disposable files only in this D run."""
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import cleanup_training as cleanup
from w01_inventory import HERE, digest, exact_local, stamp


class WindowsCleanupTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(dir=HERE)
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.a, self.b, self.survivor = (self.root / name for name in ("a", "b", "archive"))
        self.a.write_bytes(b"a small physical training object")
        os.link(self.a, self.b)
        self.survivor.write_bytes(self.a.read_bytes())
        current = stamp(self.a)
        self.group = dict(case="test", member="bins", sha256=digest(self.a), size=current["size"],
                          mtime_ns=current["mtime_ns"], ntfs_id=current["id"], paths=[str(self.a), str(self.b)])
        for guard in (patch.object(cleanup, "OPS", self.root / "journal"),
                      patch.object(cleanup, "exact_local", lambda p: exact_local(p, self.root))):
            guard.start()
            self.addCleanup(guard.stop)

    def go(self, apply):
        return cleanup.retire(self.group, {"survives": str(self.survivor)}, "test-plan", apply, {})

    def test_dry_run_then_apply_and_retry(self):
        self.assertEqual(self.go(False)["paths_pending_before"], 2)
        self.assertFalse((self.root / "journal").exists())
        self.assertEqual(self.go(True)["paths_pending_before"], 2)
        self.assertFalse(self.a.exists())
        self.assertFalse(self.b.exists())
        self.assertEqual(self.go(True)["paths_pending_before"], 0)
        self.assertEqual(digest(self.survivor), self.group["sha256"])

    def test_unlisted_hard_link_is_protected(self):
        unrelated = self.root / "raw_state"
        os.link(self.a, unrelated)
        with self.assertRaisesRegex(ValueError, "unlisted alias"):
            self.go(True)
        self.assertEqual(stamp(unrelated)["links"], 3)

    def test_unjournaled_absence_is_rejected(self):
        self.a.unlink()
        with self.assertRaisesRegex(ValueError, "Unjournaled missing"):
            self.go(True)
        self.assertTrue(self.b.exists())

    def test_replaced_file_and_bad_hash_are_rejected(self):
        self.group["sha256"] = "0" * 64
        with self.assertRaisesRegex(ValueError, "Content changed under lock"):
            self.go(True)
        self.b.unlink()
        self.b.write_bytes(self.a.read_bytes())
        with self.assertRaisesRegex(ValueError, "unlisted alias"):
            self.go(True)
        self.assertTrue(self.a.exists())

    def test_interruption_after_unlink_before_completion_receipt(self):
        native_unlink = cleanup.checked_handle_unlink
        def interrupt(path, group, links):
            native_unlink(path, group, links)
            raise RuntimeError("simulated restart")
        with patch.object(cleanup, "checked_handle_unlink", interrupt), self.assertRaisesRegex(RuntimeError, "restart"):
            self.go(True)
        self.assertFalse(self.a.exists())
        self.assertTrue(self.b.exists())
        self.assertEqual(self.go(True)["paths_pending_before"], 1)
        self.assertTrue(self.survivor.exists())


if __name__ == "__main__":
    unittest.main(verbosity=2)
