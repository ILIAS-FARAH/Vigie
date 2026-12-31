"""Rapport du jury sans accès aux images ou aux annotations personnelles."""
import unittest

from src.review_report import Counts, VideoReview, render_report


class ReportTests(unittest.TestCase):
    def test_partial_and_multipage(self):
        video = VideoReview(name="Démo.avi", seconds=30, profile="initial",
                            scores={"nod": Counts(attendus=0, detectes=0, fausses_alertes=1)})
        pdf = render_report([video] * 7)
        self.assertTrue(pdf.startswith(b"%PDF-"))
        self.assertEqual(pdf.count(b"/Type /Page\n"), 3)

    def test_reject_empty_and_inconsistent(self):
        video = VideoReview(name="x", seconds=5, profile="webcam", scores={})
        with self.assertRaises(ValueError):
            render_report([])
        with self.assertRaises(ValueError):
            render_report([video])
        video.scores["closed"] = Counts(attendus=1, detectes=2, fausses_alertes=0)
        with self.assertRaises(ValueError):
            render_report([video])
