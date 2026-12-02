"""Regression tests for OP3DSG input calibration and capture pairing."""

import hashlib
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
from PIL import Image

from export_rgbd import export_capture
from geometry import backproject_mask, transform_points


class ExportRgbdTest(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.capture = Path(temporary.name) / "capture"
        self.capture.mkdir()
        self.export = self.capture.parent / "export"
        self.pose = np.array([[0, -1, 0, 0.4], [1, 0, 0, -0.3],
                              [0, 0, 1, 0.7], [0, 0, 0, 1]])
        self.intrinsics = {"fx": 170, "fy": 150, "cx": 2, "cy": 1.5}
        self.depth = np.full((3, 4), 0.4, dtype=np.float32)

    def write_frame(self, frame):
        stem = f"frame_{frame:04d}"
        rgb = np.zeros((3, 4, 3), dtype=np.uint8)
        rgb[..., 0] = frame
        Image.fromarray(rgb).save(self.capture / f"{stem}_rgb.png")
        np.save(self.capture / f"{stem}_depth.npy", self.depth)
        metadata = {
            "frame": frame, "width": 4, "height": 3,
            "depth_encoding": "float32_le_meters",
            "world_from_camera_optical": self.pose.tolist(),
            "intrinsics_opencv": self.intrinsics,
            "capture_fingerprints": {
                "rgb_sha256": hashlib.sha256(rgb.tobytes()).hexdigest(),
                "depth_sha256": hashlib.sha256(self.depth.tobytes()).hexdigest(),
            },
        }
        (self.capture / f"{stem}_camera.json").write_text(json.dumps(metadata), encoding="utf-8")

    def test_export_matches_native_scene_graph_rays(self):
        self.write_frame(12)
        self.pose[0, 3] = 0.7
        self.write_frame(2)
        self.assertEqual(export_capture(self.capture, self.export), 2)
        with Image.open(self.export / "rgb/000000.png") as image:
            self.assertEqual(image.getpixel((1, 1)), (2, 0, 0))
        depth = np.load(self.export / "depth/000000.npy", allow_pickle=False)
        np.testing.assert_array_equal(depth, self.depth)
        pose = np.loadtxt(self.export / "poses/000000.txt")
        matrix = np.loadtxt(self.export / "intrinsics.txt")
        optical, pixels = backproject_mask(
            self.depth, np.ones_like(self.depth, dtype=bool), self.intrinsics, 0.01, 1, 100)
        row, col = pixels.T
        z = depth[row, col].astype(float)
        rays = np.linalg.solve(matrix, np.stack((col, row, np.ones_like(col)))).T
        np.testing.assert_allclose(transform_points(rays * z[:, None], pose),
                                   transform_points(optical, self.pose), atol=1e-8)

    def test_mismatched_depth_does_not_publish_partial_export(self):
        self.write_frame(0)
        self.write_frame(1)
        np.save(self.capture / "frame_0001_depth.npy", self.depth * 2)
        with self.assertRaisesRegex(ValueError, "frame_0001: RGB or depth differs"):
            export_capture(self.capture, self.export)
        self.assertFalse(self.export.exists())


if __name__ == "__main__":
    unittest.main()
