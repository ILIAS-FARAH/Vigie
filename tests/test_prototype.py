"""Cas déterministes sur signaux contrôlés. Aucun accès à la caméra."""
import unittest
import tempfile
from pathlib import Path
import numpy as np

from src.calibrator import CalibrationResult, AutoCalibrator
from src.decision_engine import DecisionEngine
from src.detector import FaceMetrics, eye_contrast
from src.feature_engineer import FeatureEngineer
from src.observation import Observation
from train_model import _label_for_frame, _make_cv, _read_annotations
from src.logger_analytics import derive_subject_info


def sample(ear=.3, mar=.2, pitch=0., yaw=0.):
    return FaceMetrics(detected=True, ear=ear, mar=mar, pitch=pitch, yaw=yaw, head_pose_valid=True)


class Prototype(unittest.TestCase):
    def setUp(self):
        self.engine = DecisionEngine(CalibrationResult(.3,.234,0,0,90,90,0,3000))

    def test_calibration(self):
        cal = AutoCalibrator()
        for t in range(0,3001,50):
            ref = cal.update(sample(.12 if t==500 else .3),t)
        self.assertAlmostEqual(ref.ear_threshold,.234)
        self.assertFalse(ref.used_fallback)

    def test_blink_400_ms(self):
        for t in range(0,400,40):
            self.engine.update(sample(.15),t)
        self.assertEqual(self.engine.update(sample(),400).level,0)
        self.assertEqual(len(self.engine.normal_blinks),1)

    def webcam_engine(self):
        cal = AutoCalibrator(webcam=True)
        for t in range(0, 3001, 50):
            ref = cal.update(sample(.3287), t)
        self.assertAlmostEqual(ref.ear_threshold, .19722)
        return DecisionEngine(ref)

    def test_webcam_relaxed_eyes_and_brief_blinks(self):
        engine = self.webcam_engine()
        for t in range(0, 8000, 50):
            out = engine.update(sample(.231), t)
            self.assertFalse(out.eye_closed)
            self.assertEqual(out.level, 0)
        for duration in (150, 477, 514, 799):
            start = t + 50
            for t in range(start, start + duration, 40):
                self.assertEqual(engine.update(sample(.03), t).level, 0)
            t = start + duration
            out = engine.update(sample(.2383), t)
            self.assertFalse(out.eye_closed)
            self.assertEqual(out.level, 0)
        self.assertEqual(engine.stats.max_level, 0)

    def test_webcam_sustained_closure_and_recovery(self):
        engine = self.webcam_engine()
        levels = [engine.update(sample(.03), t).level for t in range(0, 2100, 100)]
        self.assertEqual([levels[i] for i in (7, 8, 10, 20)], [0, 1, 2, 3])
        self.assertFalse(engine.update(sample(.231), 2100).eye_closed)
        self.assertEqual(engine.update(sample(.231), 2200).level, 0)
        self.assertEqual(engine.update(sample(.03), 2300).level, 0)

    def test_progression(self):
        levels = [self.engine.update(sample(.10),t).level for t in range(0,2100,100)]
        self.assertEqual([levels[k] for k in (4,5,10,20)],[0,1,2,3])
        self.engine.update(sample(),2100)
        self.assertEqual(len(self.engine.critical_closures),1)

    def test_missing(self):
        for t in range(0,3500,100):
            f = None if t%400==0 else sample(.12)
            self.assertEqual(self.engine.update(f,t).level,0)
        self.assertFalse(self.engine.prolonged_closures)

    def test_timestamp_gap(self):
        self.engine.update(sample(.12),0)
        self.assertEqual(self.engine.update(sample(.12),3000).level,0)

    def test_yawn_and_nod(self):
        for t in range(0,2100,100):
            out=self.engine.update(sample(mar=.8,pitch=-20),t)
        self.assertTrue(out.yawn_active and out.nod_active)
        self.assertEqual(out.level,3)
        self.engine.finalize()
        self.assertEqual(len(self.engine.nods),1)
        self.assertEqual(len(self.engine.yawns),1)

    def test_yaw_guard(self):
        for t in range(0,1500,100):
            self.assertEqual(self.engine.update(sample(pitch=-20,yaw=45),t).level,0)

    def test_contrast(self):
        points = np.full((478,2),10.)
        self.assertEqual(eye_contrast(np.full((22,22,3),30,dtype=np.uint8),points),0.)

    def test_rolling_time(self):
        obs=Observation(1500)
        for t in range(0,2001,200):
            ratio,cov=obs.update(t,t<1000)
        self.assertAlmostEqual(ratio,1/3)
        self.assertEqual(cov,1)
        self.assertIsNone(obs.update(4100,False)[0])

    def test_perclos_units_and_window(self):
        f=FeatureEngineer(.3,0,.234,window_size=3)
        for i,eye in enumerate([.3,.2,.2,.3]):
            data=f.update(sample(eye),i*100)
        self.assertAlmostEqual(data["perclos"],2/3)
        self.assertAlmostEqual(data["closed_peak_6s"],.1)
        f.reset()
        self.assertIsNone(f.update(sample(),1000))

    def test_validation_by_subject(self):
        group=np.array([derive_subject_info(f"Sujet{i}_Homme_{g}Lunettes.avi")[0]
                        for i in [1,2] for g in ["Avec","Sans"]])
        for a,b in _make_cv(group).split(group,groups=group):
            self.assertFalse(set(group[a]) & set(group[b]))
        with self.assertRaises(ValueError):
            _make_cv(group[:2])

    def test_annotation_bounds(self):
        def label(t):
            return _label_for_frame(video_name="test.avi",time_s=t,baseline_level=3,folder_label=None,
                                    annotations={"test.avi":[(0.,1.,1),(1.,2.,2)]})
        self.assertEqual(label(1),2)
        self.assertIsNone(label(2))

    def test_overlapping_annotations(self):
        with tempfile.TemporaryDirectory() as folder:
            path=Path(folder)/"test.csv"
            path.write_text("video,start_s,end_s,label\na,0,3,0\na,2,4,2\n")
            with self.assertRaises(ValueError):
                _read_annotations(path)


if __name__ == "__main__":
    unittest.main()
