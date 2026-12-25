"""Contrôles DMD autonomes, sans vidéos, poids ou GPU."""
import csv
import json
from pathlib import Path
import unittest
from unittest.mock import patch

import numpy as np

from src.data.audit_dmd import inspect, intervals, validate
from src.data.parse_annotations import contiguous
from src.dmd import AUDIT, PROCESSED, check_splits, config, load, save
from src.vision_dmd import Cropper, sample_video
from src.eval.episodes import CLOSED, OPEN, ClosureTimer, score_session, summarize


class TestEpisodes(unittest.TestCase):
    def test_inclusive_and_short_miss(self):
        result = score_session([(1, 2), (3, 9)], [(0, OPEN), (3, CLOSED), (6, CLOSED),
                                                (9, CLOSED), (12, CLOSED)], 10)
        short, long = result["episodes"]
        self.assertFalse(short["covered"])
        self.assertAlmostEqual(short["duration_s"], .2)
        self.assertAlmostEqual(long["delay_s"], .6)
        self.assertEqual(result["alerts_s"], [.9])
        self.assertEqual(summarize(result["episodes"])["recall"], .5)
        self.assertIsNone(summarize([short])["p95_s"])

    def test_tracking_lost_resets_pending_and_active(self):
        timer = ClosureTimer()
        states = [timer.update(i/3, label) for i, label in enumerate(
            [CLOSED, CLOSED, "TRACKING_LOST", CLOSED, CLOSED, CLOSED, CLOSED,
             "TRACKING_LOST", CLOSED, None, OPEN])]
        self.assertEqual(states, ["PENDING", "PENDING", "TRACKING_LOST", "PENDING",
                                  "PENDING", "ALERT", "ACTIVE", "TRACKING_LOST",
                                  "PENDING", "UNKNOWN", "OPEN"])

    def test_gap_and_false_alert(self):
        result = score_session([], [(i, CLOSED) for i in (0, 3, 10, 13, 16, 19)], 10)
        self.assertEqual(result["unmatched_s"], [1.6])
        with self.assertRaises(ValueError):
            score_session([], [(1, OPEN), (1, CLOSED)], 10)

    @unittest.skipUnless(Path("reports/dmd_baseline/errors.csv").is_file(), "Baseline locale requise")
    def test_historical_replay(self):
        from src.eval.episodes import replay
        report = replay()
        self.assertEqual((report["overall"]["n"], report["overall"]["covered"]), (63, 59))
        self.assertEqual(len(report["error_sequences"]), 15)
        self.assertEqual(sum(len(s["lost_s"]) for s in report["sessions"].values()), 3)
        self.assertEqual(report["false_alerts"], 4)


class TestDmd(unittest.TestCase):
    def test_p1_fallback(self):
        import tempfile
        from src.eval.artifacts import load_alerts
        with tempfile.TemporaryDirectory() as tmp:
            params, weights, report = load_alerts(Path(tmp))
            self.assertFalse(list(Path(tmp).glob("subject_1.*")))
            self.assertEqual(params["source"], "P1_PROVISIONAL")
        self.assertEqual((params["fps"], params["threshold"], params["hold_s"]), (3, .5, .6))
        self.assertIsNone(weights)
        self.assertIsNone(report)

    def test_colab_alert_archive(self):
        import hashlib
        import tempfile
        from zipfile import ZipFile
        from src.eval.artifacts import load_alerts
        best = dict(threshold=.8, hold_s=.6, fps=3, long=dict(recall=1, hits=2, n=2), false_alerts=0,
                    false_per_hour=0, overall=dict(hits=2, p95_s=.7))
        folds = [dict(subject=s, selected=best, validation_grid=[best], test_calibrated=best,
                      test_reference=dict(best, threshold=.5)) for s in config()["subjects"]]
        from src.eval.calibrate import summary_row
        from src.models.dataset import fingerprint
        files = {"calibration.json": json.dumps(dict(folds=folds)).encode(),
                 "summary.md": summary_row(folds[0]).encode(), "protocol.json": json.dumps(config()).encode(),
                 "subject_1/best.pt": b"weights",
                 "subject_1/groups.json": json.dumps(dict(train=[6,7,9,10,13], val=[5], test=[1])).encode()}
        files["inputs.sha256.json"] = json.dumps({p.as_posix(): hashlib.sha256(p.read_bytes()).hexdigest()
            for p in (PROCESSED/"splits.json", PROCESSED/"samples.csv")}).encode()
        files["subject_1/run.json"] = json.dumps(dict(config=config(), params=dict(
            device="cuda", cuda="12.8", torch_version="2.9.1+cu128", dataset=fingerprint()))).encode()
        files["subject_1/history.json"] = b"[]"
        files["subject_1/manifest.json"] = json.dumps({"sha256": {
            k: hashlib.sha256(v).hexdigest() for k,v in files.items() if k.startswith("subject_1/")}}).encode()
        with tempfile.TemporaryDirectory(dir=".") as tmp:
            root = Path(tmp).resolve().relative_to(Path.cwd())
            hashes = {name: hashlib.sha256(v).hexdigest() for name,v in files.items()}
            for valid in (True, False):
                with ZipFile(root / "run.zip", "w") as z:
                    for name, content in files.items():
                        z.writestr(name, content)
                    z.writestr("sha256.json", json.dumps(hashes))
                if valid:
                    with patch("src.eval.artifacts.comparison", side_effect=PermissionError("lecture seule")):
                        self.assertEqual(load_alerts(root)[0]["threshold"], .8)
                    self.assertFalse(list(root.glob("subject_1.*")))
                    self.assertEqual(load_alerts(root, write_reports=True)[0]["threshold"], .8)
                    self.assertTrue((root/"subject_1.md").is_file())
                    report = load(root/"subject_1.json")
                    self.assertEqual(report["checkpoint"], "subject_1/best.pt")
                    self.assertEqual(report["validation_selected"], best)
                    reference = folds[0]["test_reference"]
                    self.assertEqual((reference["fps"], reference["threshold"], reference["hold_s"]),
                                     (3, .5, .6))
                    for k in ("false_alerts", "false_per_hour", "recall_pct"):
                        self.assertEqual(report["delta"][k], report["after"][k] - report["before"][k])
                    files["summary.md"] = b"modified"
                else:
                    with self.assertRaisesRegex(ValueError, "SHA-256"):
                        load_alerts(root)
            # Même avec un manifeste recalculé, le résumé falsifié doit être refusé.
            with ZipFile(root / "run.zip", "w") as z:
                for name, content in files.items():
                    z.writestr(name, content)
                hashes["summary.md"] = hashlib.sha256(files["summary.md"]).hexdigest()
                z.writestr("sha256.json", json.dumps(hashes))
            with self.assertRaisesRegex(ValueError, "summary.md"):
                load_alerts(root)

    def test_truncated(self):
        with patch("src.data.audit_dmd.load", side_effect=json.JSONDecodeError("EOF", "{", 1)):
            row = inspect(Path("broken.json"), 1, False)
        self.assertIn("tronqué", row["errors"][0])

    def test_local_unknown_and_inconsistent(self):
        spans = [{"frame_start": 0, "frame_end": 0}]
        driver = dict(type="driver", name="10", frame_intervals=spans, object_data={
            "boolean": [{"name": "glasses", "val": False}], "num": [{"name": "age", "val": 30}],
            "text": [{"name": "gender", "val": "Male"}]})
        doc = dict(metadata={"schema_version": "1.0.0"}, objects={"0": driver}, frame_intervals=spans,
                   actions={}, frames={"0": {"actions": {"4": {}}}})
        self.assertEqual(validate(doc, 10)["actions"]["4"], "UNKNOWN_ID")
        for name in ("blinks/blinking", "eyes_state/undefined"):
            doc["actions"]["4"] = dict(type=name, frame_intervals=spans)
            self.assertEqual(validate(doc, 10)["actions"]["4"], name)
        doc["actions"]["4"]["frame_intervals"] = []
        with self.assertRaises(ValueError):
            validate(doc, 10)

    def test_contiguous_inclusive(self):
        self.assertEqual(list(contiguous([4, 3, 0, 4, 6])), [(0, 0), (3, 4), (6, 6)])
        self.assertEqual(intervals([dict(frame_start=2, frame_end=4)]), {2, 3, 4})
        with self.assertRaises(ValueError):
            intervals([dict(frame_start=4, frame_end=3)])

    def test_groups(self):
        cfg = config()
        members = set(cfg["subjects"])
        self.assertEqual(set(check_splits(cfg["splits"], members)), members)
        for groups in (dict(train=[1, 5], val=[5], test=[7]), dict(train=[1], val=[5], test=[])):
            with self.assertRaises(ValueError):
                check_splits(groups, {1, 5, 7})

    def test_no_raw_write(self):
        with patch.object(Path, "write_text"), patch.object(Path, "mkdir"), self.assertRaises(ValueError):
            save(Path("data/raw/forbidden.json"), {})

    def test_stream_and_release(self):
        with patch("src.vision_dmd.cv2.VideoCapture") as mock:
            cap = mock.return_value
            cap.get.side_effect = [29.76, 101]
            cap.grab.side_effect = [True]*101 + [False]
            cap.retrieve.return_value = (True, None)
            indices = [i for i, _ in sample_video(Path("test.mp4"), 29.76, 3)]
            self.assertEqual(indices, [round(i*29.76/3) for i in range(11)])
            cap.release.assert_called_once()

    def test_crop_none(self):
        crop = Cropper({"size": [96, 40], "crop": "none"})
        self.assertEqual(crop(np.zeros((40, 50, 3), dtype=np.uint8)).shape, (40, 96))

    @unittest.skipUnless(AUDIT.is_file() and (PROCESSED / "samples.csv").is_file(),
                         "Intégration après construction du dataset")
    def test_samples_against_openlabel(self):
        cfg = config()
        split = load(PROCESSED / "splits.json")
        owners = check_splits({k: split[k] for k in cfg["splits"]}, set(cfg["subjects"]))
        with (PROCESSED / "samples.csv").open(newline="", encoding="utf-8") as f:
            rows = list(csv.DictReader(f))
        self.assertEqual(len(rows), len({r["path"] for r in rows}))
        self.assertEqual({r["session"] for r in rows}, set(split["sessions"]))
        for session in load(AUDIT)["sessions"]:
            annotations = load(Path(session["annotation"]))["openlabel"]
            selected = [r for r in rows if r["session"] == session["session"]]
            self.assertTrue(selected)
            sid = session["subject_id"]
            for row in selected:
                self.assertEqual((int(row["subject_id"]), row["split"]), (sid, owners[sid]))
                self.assertEqual(row["glasses"], str(session["glasses"]))
                self.assertTrue(Path(row["path"]).is_file())
                frame = int(row["video_frame"]) + session["videos"]["face_camera"]["shift"]
                self.assertEqual(int(row["annotation_frame"]), frame)
                keys = annotations["frames"][str(frame)]["actions"]
                self.assertIn(row["label"], [session["actions"][key] for key in keys])


class TestDmdTorch(unittest.TestCase):
    def test_alert_levels_and_loss(self):
        from src.api.predict import EyeAlert
        engine = EyeAlert(dict(threshold=.8, hold_s=.6, fps=3))
        self.assertEqual([engine.update(i/3, .8) for i in range(7)], [0,0,1,2,2,2,3])
        self.assertIsNone(engine.update(7/3, None))
        self.assertEqual(engine.update(8/3, .95), 0)
        self.assertEqual(engine.update(3, .79), 0)
        self.assertIsNone(engine.timer.start)

    def test_cv_groups_and_sessions(self):
        from src.models.cv import folds, partition
        cfg = config()
        subjects = cfg["subjects"]
        rows = [dict(subject_id=s, session=f"{s}-{i}") for s in subjects for i in range(2)]
        plans = folds(subjects)
        self.assertCountEqual([g["test"][0] for g in plans], subjects)
        self.assertCountEqual([g["val"][0] for g in plans], subjects)
        for groups in plans:
            sets = partition(rows, groups)
            self.assertEqual([len(sets[k]) for k in ("train","val","test")], [10,2,2])
            for role, batch in sets.items():
                self.assertEqual({r["subject_id"] for r in batch}, set(groups[role]))
        with self.assertRaises(ValueError):
            partition(rows + [dict(subject_id=5, session="1-0")], plans[0])

    def test_cv_requires_cuda(self):
        from src.models.cv import run_cv
        with patch("torch.cuda.is_available", return_value=True), self.assertRaisesRegex(RuntimeError, "CUDA"):
            run_cv("cpu")
        with patch("torch.cuda.is_available", return_value=False), self.assertRaisesRegex(RuntimeError, "CUDA"):
            run_cv()

    def test_cv_zip_integrity(self):
        import hashlib
        import tempfile
        from zipfile import ZipFile
        from src.models.cv import verify
        manifest = {"fold/test.csv": hashlib.sha256(b"predictions").hexdigest()}
        with tempfile.TemporaryDirectory() as folder:
            archive = Path(folder) / "cv.zip"
            for payload in (b"predictions", b"altered"):
                with ZipFile(archive, "w") as z:
                    z.writestr("fold/test.csv", payload)
                    z.writestr("sha256.json", json.dumps(manifest))
                if payload == b"altered":
                    with self.assertRaises(ValueError):
                        verify(archive)
                else:
                    verify(archive)

    def test_calibration_grid_and_gap(self):
        from src.eval.calibrate import evaluate_setting, select
        grid = [(i, .95 if i < 5 else .62, True) for i in range(9)]
        data = [(grid[:5] + [(5, None, True)] + grid[6:], [(0,4)], 3, 9)]
        low = evaluate_setting(data, .5, .6, 3)
        high = evaluate_setting(data, .8, .6, 3)
        self.assertEqual((low["false_alerts"], high["false_alerts"]), (1,0))
        self.assertIs(select([low, high]), high)
        self.assertEqual(evaluate_setting(data, .8, .6, 1)["long"]["recall"], 1.)
        with self.assertRaises(ValueError):
            evaluate_setting(data, .8, .6, 6)

    def test_gpu_required_before_training(self):
        from src.models.train import train
        with patch("torch.cuda.is_available", return_value=True), self.assertRaisesRegex(RuntimeError, "CUDA"):
            train(True, "cpu")
        with patch("torch.cuda.is_available", return_value=False), self.assertRaisesRegex(RuntimeError, "CUDA"):
            train(False, "cuda")

    @classmethod
    def setUpClass(cls):
        try:
            import torch
        except ImportError:
            raise unittest.SkipTest("Installer PyTorch pour les tests ML")

    def test_colab_pool_grid(self):
        import torch
        from src.models.baseline import SpatialPool
        x = torch.randn(2, 3, 5, 12, requires_grad=True)
        expected = torch.nn.functional.adaptive_avg_pool2d(x, (3, 6))
        result = SpatialPool.grid(x)
        torch.testing.assert_close(result, expected)
        torch.testing.assert_close(torch.autograd.grad(result.sum(), x)[0],
                                   torch.autograd.grad(expected.sum(), x)[0])

    def test_glasses_and_imbalance(self):
        from src.eval.metrics import breakdown
        rows = [dict(subject_id="1", glasses="True")]*3
        result = breakdown(rows, np.array([0, 0, 1]), np.array([[1, 0]]*3), ["open", "close"])
        self.assertIsNone(result["glasses"]["False"])
        self.assertAlmostEqual(result["overall"]["f1_macro"], .4)
        self.assertEqual(result["subject_id"]["1"]["confusion"], [[2, 0], [1, 0]])

    def test_prediction_and_missing_face(self):
        from src.api.predict import predict_video_or_frames
        from src.models.baseline import network
        frame = np.zeros((40, 96, 3), np.uint8)
        bundle = dict(classes=["open", "close"], sampling={})
        with patch("src.api.predict.restore", return_value=(network(2).eval(), bundle)), \
                patch("src.api.predict.Cropper") as crop:
            crop.return_value.side_effect = [frame[:, :, 0], None]
            pred = list(predict_video_or_frames(iter([frame, frame]), fps=2))
        self.assertAlmostEqual(sum(pred[0]["probabilities"].values()), 1, places=5)
        self.assertEqual(pred[1]["status"], "TRACKING_LOST")
        self.assertIsNone(pred[1]["label"])
        self.assertEqual(pred[1]["time_s"], .5)

    def test_api_alert_sequence_and_tracking_reset(self):
        import torch
        from src.api.predict import predict_video_or_frames
        from src.eval.artifacts import P1
        frame = np.zeros((40, 96, 3), np.uint8)
        bundle = dict(classes=[OPEN, CLOSED], sampling={})
        with patch("src.api.predict.load_alerts", return_value=(P1, None, None)), \
                patch("src.api.predict.restore") as restore, patch("src.api.predict.Cropper") as crop:
            restore.return_value = (lambda x: torch.tensor([[0., 5.]]), bundle)
            gray = frame[:, :, 0]
            crop.return_value.side_effect = [gray]*7 + [None]*5 + [gray]*3
            results = list(predict_video_or_frames([frame]*15, fps=3))
        self.assertEqual([r["level"] for r in results[:7]], [0, 0, 1, 2, 2, 2, 3])
        self.assertEqual([(r["status"], r["level"]) for r in results[7:12]],
                         [("TRACKING_LOST", None)]*5)
        self.assertEqual([(r["status"], r["level"]) for r in results[12:]],
                         [("OK", 0), ("OK", 0), ("OK", 1)])

    def test_api_closure_threshold_override(self):
        import torch
        from src.api.predict import predict_video_or_frames
        from src.eval.artifacts import P1
        frame = np.zeros((40, 96, 3), np.uint8)
        bundle = dict(classes=[OPEN, CLOSED], sampling={})
        model = lambda x: torch.tensor([[0., 0.5]])  # p_close ≈ 0,62
        with patch("src.api.predict.load_alerts", return_value=(dict(P1, threshold=.8), None, None)), \
                patch("src.api.predict.restore", return_value=(model, bundle)), \
                patch("src.api.predict.Cropper") as crop:
            crop.return_value.return_value = frame[:, :, 0]
            for options, threshold, label, level in (({}, .5, CLOSED, 1),
                                                    ({"threshold": .7}, .7, OPEN, 0)):
                result = list(predict_video_or_frames([frame]*3, fps=3, **options))[-1]
                self.assertEqual((result["threshold"], result["label"], result["level"]),
                                 (threshold, label, level))
            with self.assertRaisesRegex(ValueError, "seuil"):
                next(predict_video_or_frames([frame], threshold=1.1))
