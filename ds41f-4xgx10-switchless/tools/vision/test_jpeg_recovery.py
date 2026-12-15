"""CPU-only tests for JPEG recovery and the image embedding cache."""
import base64
import hashlib
import io
import os
import subprocess
import unittest
from unittest.mock import patch

from PIL import Image, ImageFile
import torch

import jpeg_recovery
from test_encoder_limits import load_encoder


def jpeg():
    out = io.BytesIO()
    Image.new("RGB", (256, 256), "red").save(out, "JPEG", quality=95)
    return out.getvalue()


def record(raw):
    return {"data": base64.b64encode(raw).decode()}


def strict_measure(raw):
    with Image.open(io.BytesIO(raw)) as image:
        image.load()
        return raw, torch.zeros(3, dtype=torch.int64), (1, 1, 1, 1)


class JpegRecoveryTests(unittest.TestCase):
    def setUp(self):
        self.enc = load_encoder()
        self.enc.measure = strict_measure
        self.raw = jpeg()
        self.short = self.raw[:-32]
        for setting in (patch.dict(os.environ, {"VISION_RECOVER_TRUNCATED_JPEG": "1"}),
                        patch.object(ImageFile, "LOAD_TRUNCATED_IMAGES", False)):
            setting.start()
            self.addCleanup(setting.stop)

    def test_strict_first_then_recover_and_reuse_original_hash(self):
        enc = self.enc
        enc._CACHE_CAP_BYTES = 1 << 20
        enc._mem_avail_mib = lambda: 8192
        with self.assertRaisesRegex(OSError, "image file is truncated"):
            strict_measure(self.short)
        with patch.object(enc, "recover_truncated_jpeg", wraps=jpeg_recovery.recover_truncated_jpeg) as retry:
            out, _ = enc.handle({"images": [record(self.raw), record(self.short), record(self.short)]})
            retry.assert_called_once_with(self.short)
        self.assertEqual(len(enc.calls), 2)
        self.assertEqual(enc.calls[0], self.raw)
        with Image.open(io.BytesIO(enc.calls[1])) as image:
            self.assertEqual((image.format, image.size), ("PNG", (256, 256)))
            self.assertGreater(image.getpixel((64, 64))[0], 240)
        self.assertFalse(ImageFile.LOAD_TRUNCATED_IMAGES)
        self.assertTrue(out[2]["cached"])
        self.assertEqual(out[1]["hash"], int.from_bytes(hashlib.sha256(self.short).digest()[:8], "little"))
        self.assertEqual(out[1]["hash"], out[2]["hash"])

    def test_recovered_rows_count_before_encoding(self):
        with self.assertRaises(self.enc.TooManyRows):
            self.enc.handle({"images": [record(self.short)], "max_rows": 2})
        self.assertEqual(self.enc.calls, [])
        self.assertFalse(self.enc._embed_cache)

    def test_recovery_applies_exif_orientation(self):
        out = io.BytesIO()
        image = Image.new("RGB", (256, 128), "red")
        exif = image.getexif()
        exif[274] = 6
        image.save(out, "JPEG", exif=exif)
        recovered, _, _ = self.enc.measure_with_recovery(out.getvalue()[:-32])
        with Image.open(io.BytesIO(recovered)) as rotated:
            self.assertEqual(rotated.size, (128, 256))
            self.assertNotIn(274, rotated.getexif())

    def test_pixel_and_output_limits(self):
        for name in ("MAX_PIXELS", "MAX_OUTPUT"):
            with self.subTest(name=name), patch.object(jpeg_recovery, name, 1):
                with self.assertRaises(ValueError):
                    jpeg_recovery._decode(self.short)
                self.assertFalse(ImageFile.LOAD_TRUNCATED_IMAGES)

    def test_disabled_or_unrelated_errors_do_not_start_a_child(self):
        with patch.object(jpeg_recovery.subprocess, "run") as child:
            with patch.dict(os.environ, {"VISION_RECOVER_TRUNCATED_JPEG": "0"}):
                with self.assertRaisesRegex(OSError, "image file is truncated"):
                    self.enc.measure_with_recovery(self.short)
            with patch.object(self.enc, "measure", side_effect=OSError("other decoder failure")):
                with self.assertRaisesRegex(OSError, "other decoder failure"):
                    self.enc.measure_with_recovery(self.short)
            self.assertIsNone(jpeg_recovery.recover_truncated_jpeg(b"not jpeg"))
            with patch.object(jpeg_recovery, "MAX_INPUT", 10):
                self.assertIsNone(jpeg_recovery.recover_truncated_jpeg(self.short))
            child.assert_not_called()

    def test_helper_failure_preserves_original_error(self):
        with patch.object(jpeg_recovery.subprocess, "run", side_effect=subprocess.TimeoutExpired("helper", 15)):
            with self.assertRaisesRegex(OSError, "image file is truncated"):
                self.enc.handle({"images": [record(self.short)]})
        self.assertFalse(self.enc._embed_cache)
        self.assertIsNone(jpeg_recovery.recover_truncated_jpeg(b"\xff\xd8broken"))


if __name__ == "__main__":
    unittest.main()
