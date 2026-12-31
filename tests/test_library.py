"""Sauvegarde et rechargement de Vigie en répertoire isolé."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch
from uuid import uuid4

from src.library import Conflict, SaveRequest, catalogue, save_session


class LibraryTests(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name) / "library"
        self.temporary = Path(tmp.name) / "work"
        self.key = uuid4()
        self.source = self.temporary / self.key.hex
        self.source.mkdir(parents=True)
        self.payload = SaveRequest(name="demo.mp4", recorded=False, revision=0,
                                   reviews={k: {"ranges": [], "done": False}
                                            for k in ("closed", "yawn", "nod")})
        rows = [[t, None, None, None, level, None, "Clignement lent" if level else "N0"]
                for t, level in [(0, 0), (1, 1), (2, 1), (3, 0)]]
        (self.source / "session.json").write_text(json.dumps({
            "id": self.key.hex, "seconds": 4, "rows": rows, "summary": {"frames": 4}
        }), encoding="utf-8")
        (self.source / "video.mp4").write_bytes(b"test")

    def save(self):
        return save_session(self.root, self.temporary, self.key, self.payload)

    def test_restart_annotations_and_stale_update(self):
        self.payload.reviews.closed.ranges = [(0, 2500)]
        self.assertEqual(self.save().revision, 1)
        self.temporary.rename(self.temporary.with_name("old"))
        entry, = catalogue(self.root)["items"]
        self.assertEqual([s[0] for s in entry.signals], [0, 1, 3])
        self.assertEqual(entry.reviews.closed.ranges, [(0, 2500)])
        folder = self.root / self.key.hex
        self.assertEqual((folder / "video.mp4").read_bytes(), b"test")
        self.assertEqual(json.loads((folder / "session.json").read_bytes())["summary"]["frames"], 4)
        self.payload.revision = entry.revision
        self.payload.reviews.nod.done = True
        self.assertEqual(self.save().revision, 2)
        with self.assertRaises(Conflict):
            self.save()
        self.assertTrue(catalogue(self.root)["items"][0].reviews.nod.done)

    def test_invalid_intervals_and_failed_copy_do_not_publish(self):
        for ranges in [[(0, 4001)], [(10, 100), (99, 200)]]:
            self.payload.reviews.closed.ranges = ranges
            with self.assertRaises(ValueError):
                self.save()
        self.payload.reviews.closed.ranges = []
        with patch("src.library.shutil.copyfile", side_effect=OSError("full")):
            with self.assertRaises(OSError):
                self.save()
        self.assertEqual(catalogue(self.root)["items"], [])
        self.assertTrue((self.source / "video.mp4").exists())

    def test_partial_folder_is_ignored(self):
        self.save()
        (self.root / uuid4().hex).mkdir()
        listing = catalogue(self.root)
        self.assertEqual(len(listing["items"]), 1)
        self.assertEqual(listing["skipped"], 1)
