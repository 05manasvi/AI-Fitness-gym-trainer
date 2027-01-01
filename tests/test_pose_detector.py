import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np

from detection.pose_detector import POSE_CONNECTIONS, PoseDetector


class TestPoseDetector(unittest.TestCase):

    def create_detector(self):
        with patch.object(PoseDetector, "_initialize"):
            detector = PoseDetector("test_model.task")
        return detector

    def test_pose_connections_are_valid(self):
        self.assertGreater(len(POSE_CONNECTIONS), 0)

        for start, end in POSE_CONNECTIONS:
            self.assertGreaterEqual(start, 0)
            self.assertLess(start, 33)
            self.assertGreaterEqual(end, 0)
            self.assertLess(end, 33)

    def test_detect_when_detector_is_not_ready(self):
        detector = self.create_detector()
        detector.ready = False
        detector.error = "Detector not initialized"

        result = detector.detect(
            np.zeros((100, 100, 3), dtype=np.uint8)
        )

        self.assertFalse(result["ok"])
        self.assertFalse(result["pose_detected"])
        self.assertEqual(result["landmarks"], [])
        self.assertEqual(result["error"], "Detector not initialized")

    def test_detect_empty_frame(self):
        detector = self.create_detector()
        detector.ready = True
        detector._landmarker = Mock()

        result = detector.detect(
            np.empty((0, 0, 3), dtype=np.uint8)
        )

        self.assertFalse(result["ok"])
        self.assertFalse(result["pose_detected"])
        self.assertEqual(result["landmarks"], [])
        self.assertEqual(result["error"], "Empty video frame received.")

    def test_detect_when_no_pose_is_found(self):
        detector = self.create_detector()
        detector.ready = True
        detector._backend = "solutions_pose"
        detector._landmarker = Mock()

        detector._landmarker.process.return_value = SimpleNamespace(
            pose_landmarks=None
        )

        frame = np.zeros((100, 100, 3), dtype=np.uint8)

        with patch("cv2.cvtColor", return_value=frame):
            result = detector.detect(frame)

        self.assertTrue(result["ok"])
        self.assertFalse(result["pose_detected"])
        self.assertEqual(result["landmarks"], [])
        self.assertIsNone(result["error"])

    def test_detect_successful_pose(self):
        detector = self.create_detector()
        detector.ready = True
        detector._backend = "solutions_pose"

        landmarks = [
            SimpleNamespace(
                x=0.123456,
                y=0.456789,
                z=0.111111,
                visibility=0.98765,
            )
            for _ in range(33)
        ]

        detector._landmarker = Mock()
        detector._landmarker.process.return_value = SimpleNamespace(
            pose_landmarks=SimpleNamespace(landmark=landmarks)
        )

        frame = np.zeros((100, 100, 3), dtype=np.uint8)

        with patch("cv2.cvtColor", return_value=frame):
            result = detector.detect(frame)

        self.assertTrue(result["ok"])
        self.assertTrue(result["pose_detected"])
        self.assertEqual(len(result["landmarks"]), 33)

        first = result["landmarks"][0]
        self.assertEqual(first["x"], 0.12346)
        self.assertEqual(first["y"], 0.45679)
        self.assertEqual(first["z"], 0.11111)
        self.assertEqual(first["visibility"], 0.9877)

    def test_detect_handles_inference_error(self):
        detector = self.create_detector()
        detector.ready = True
        detector._backend = "solutions_pose"
        detector._landmarker = Mock()

        detector._landmarker.process.side_effect = RuntimeError(
            "Test inference failure"
        )

        frame = np.zeros((100, 100, 3), dtype=np.uint8)

        with patch("cv2.cvtColor", return_value=frame):
            result = detector.detect(frame)

        self.assertFalse(result["ok"])
        self.assertFalse(result["pose_detected"])
        self.assertEqual(result["landmarks"], [])
        self.assertIn("Pose inference error", result["error"])

    def test_close_releases_landmarker(self):
        detector = self.create_detector()
        detector.ready = True

        mock_landmarker = Mock()
        detector._landmarker = mock_landmarker

        detector.close()

        mock_landmarker.close.assert_called_once()
        self.assertIsNone(detector._landmarker)
        self.assertFalse(detector.ready)

if __name__ == "__main__":
    unittest.main(verbosity=2)
