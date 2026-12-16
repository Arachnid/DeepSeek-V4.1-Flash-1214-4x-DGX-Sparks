"""CPU regression tests for EXIF camera orientation normalization in vision_encoder.py."""
import io
import unittest

import numpy as np
from PIL import Image

from test_encoder_limits import load_encoder


def make_jpeg(image: Image.Image, orientation):
    buf = io.BytesIO()
    exif = Image.Exif()
    if orientation is not None:
        exif[274] = orientation
    image.save(buf, format="JPEG", exif=exif)
    return buf.getvalue()


class ExifOrientationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.enc = load_encoder()

    def test_identity_and_untagged_pass_through_unchanged(self):
        img = Image.new("RGB", (64, 32), (10, 20, 30))
        for tag in (None, 1):
            raw = make_jpeg(img, tag)
            self.assertIs(self.enc._normalize_exif(raw), raw)

    def test_all_exif_orientations_transpose_dimensions_and_pixels(self):
        y, x = np.indices((48, 96), dtype=np.uint8)
        source = Image.fromarray(np.stack([x, y, x + y], axis=-1))
        transforms = {
            2: np.fliplr,
            3: lambda a: np.rot90(a, 2),
            4: np.flipud,
            5: lambda a: a.swapaxes(0, 1),
            6: lambda a: np.rot90(a, -1),
            7: lambda a: np.rot90(a.swapaxes(0, 1), 2),
            8: np.rot90,
        }
        for mode in ("RGB", "L"):
            img = source.convert(mode)
            with Image.open(io.BytesIO(make_jpeg(img, None))) as plain:
                decoded = np.asarray(plain.convert("RGB"))
            for tag, fn in transforms.items():
                with self.subTest(mode=mode, orientation=tag):
                    out = self.enc._normalize_exif(make_jpeg(img, tag))
                    with Image.open(io.BytesIO(out)) as oriented:
                        self.assertEqual(oriented.mode, "RGB")
                        self.assertNotIn(274, oriented.getexif())
                        expected = fn(decoded)
                        self.assertEqual(oriented.size, (expected.shape[1], expected.shape[0]))
                        self.assertTrue(np.array_equal(np.asarray(oriented), expected))


if __name__ == "__main__":
    unittest.main()
