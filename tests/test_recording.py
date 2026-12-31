"""Régressions du lecteur Vigie, sans ouvrir la webcam."""
import csv
from io import StringIO
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
from zipfile import ZipFile

import av
import numpy as np

from src.detector import FaceMetrics
from src.recording import Recording, analyze_video, export_bundle


class RecordingTests(unittest.TestCase):
    def test_timestamps_recalibration_alerts_and_bundle(self):
        with tempfile.TemporaryDirectory() as tmp, patch("src.recording.DrowsinessDetector") as detector:
            folder = Path(tmp)
            frame = np.zeros((80, 120, 3), np.uint8)
            session = Recording(folder)
            timestamps = [*range(0, 5600, 100), 5670, 5784, 5890]
            for t in timestamps:
                ear = .03 if 3200 <= t < 5500 else .32
                detector.return_value.process.return_value = FaceMetrics(
                    detected=t != 5670, ear=ear, ear_left=ear, ear_right=ear,
                    head_pose_valid=True, mar=.2, timestamp_ms=t)
                session.add(frame, t, reset=t == 5784)
            result = session.finish()
            self.assertEqual([e["level"] for e in result["alerts"]], [1, 2, 3, None])
            self.assertEqual(result["summary"]["starts"], 1)
            self.assertEqual(result["summary"]["lost"], 1)
            self.assertEqual(result["rows"][-1][0], 5.89)
            self.assertIsNone(result["rows"][-1][4])
            with av.open(str(session.movie)) as video:
                self.assertEqual([round(f.time*1000) for f in video.decode(video=0)], timestamps)
            with ZipFile(export_bundle(folder)) as archive:
                self.assertIsNone(archive.testzip())
                self.assertTrue(archive.read("graphiques.png").startswith(b"\x89PNG"))
                self.assertEqual(json.loads(archive.read("bilan.json"))["starts"], 1)
                self.assertEqual(archive.read("video.mp4"), session.movie.read_bytes())
                alerts = list(csv.DictReader(StringIO(archive.read("alertes.csv").decode("utf-8-sig"))))
                self.assertEqual([float(e["temps_s"]) for e in alerts], [4, 4.2, 5.2, 5.67])
            target = folder / "import"
            target.mkdir()
            detector.return_value.process.return_value = FaceMetrics(detected=False)
            imported = list(analyze_video(session.movie, target))[-1]["clip"]
            self.assertFalse(imported["summary"]["calibrated"])
            self.assertEqual(imported["summary"]["lost"], len(timestamps))
            self.assertEqual(imported["summary"]["starts"], 0)
            self.assertEqual(len(imported["alerts"]), 1)
            self.assertTrue(export_bundle(target).is_file())

    def test_non_video_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "invalid.mp4"
            path.write_bytes(b"not a movie")
            with self.assertRaises(ValueError):
                list(analyze_video(path, Path(tmp)))

