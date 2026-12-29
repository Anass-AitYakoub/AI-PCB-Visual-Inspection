"""Offline tests for image processing, filtering and inspection exports."""
import io
import sys
import unittest
from pathlib import Path

from PIL import Image
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from inspection_engine import (
    clipped_detection, context_crop, counts_by_class, decode_image, detection_report,
    draw_detections, filter_detections, image_identity, patch_pixels, png_bytes,
)


class EngineTests(unittest.TestCase):
    def setUp(self):
        self.image = Image.new("RGB", (640, 640), (80, 80, 80))

    def test_decode(self):
        image = decode_image(png_bytes(self.image))
        self.assertEqual((image.size, image.mode), ((640, 640), "RGB"))

    def test_invalid_image(self):
        with self.assertRaises(ValueError):
            decode_image(b"")

    def test_clamp_and_reject(self):
        d = clipped_detection("Short", .9, (-5, 1, 700, 20), self.image.size)
        self.assertEqual(d.xyxy, (0.0, 1.0, 640.0, 20.0))
        self.assertIsNone(clipped_detection("Open", .9, (8, 8, 4, 4), self.image.size))
        self.assertIsNone(clipped_detection("Normal", .9, (1, 1, 8, 8), self.image.size))
        self.assertIsNone(clipped_detection("Open", float("nan"), (1, 1, 8, 8), self.image.size))

    def test_filter_and_counts(self):
        d1 = clipped_detection("Short", .9, (5,5,15,15), self.image.size)
        d2 = clipped_detection("Open", .2, (5,5,15,15), self.image.size)
        self.assertEqual(filter_detections([d2, d1], .25), [d1])
        self.assertEqual(counts_by_class([d1])["Short"], 1)
        self.assertEqual(sum(counts_by_class([]).values()), 0)

    def test_context_crop_and_patch(self):
        crop = context_crop(self.image, (0,0,10,20))
        self.assertEqual(crop.size, (48,48))
        self.assertEqual(patch_pixels(crop).shape, (64,64))

    def test_annotated_image(self):
        d = clipped_detection("Open", .7, (30,30,50,50), self.image.size)
        overlay = draw_detections(self.image, [d])
        self.assertEqual(overlay.size, self.image.size)
        self.assertNotEqual(image_identity(overlay), image_identity(self.image))
        self.assertEqual(Image.open(io.BytesIO(png_bytes(overlay))).size, self.image.size)

    def test_report(self):
        d = clipped_detection("Spur", .8, (10,10,25,25), self.image.size)
        report = detection_report("YOLO11n","sample.jpg",self.image.size,.25,11.75,[d])
        self.assertEqual(report["detected_boxes"], 1)
        self.assertEqual(report["counts"]["Spur"], 1)
        self.assertEqual(report["image_size"], [640,640])


if __name__ == "__main__":
    unittest.main()
