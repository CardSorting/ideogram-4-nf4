import unittest

from image_quality import assess_pixels


class ImageQualityTests(unittest.TestCase):
    def test_rejects_blank_white(self):
        quality = assess_pixels(32, 32, [(255, 255, 255)] * 1024)

        self.assertFalse(quality.ok)
        self.assertEqual(quality.reason, "near_blank_white")

    def test_rejects_solid_color(self):
        quality = assess_pixels(32, 32, [(40, 120, 200)] * 1024)

        self.assertFalse(quality.ok)
        self.assertEqual(quality.reason, "near_solid_color")

    def test_rejects_low_detail_gray_placeholder_like_image(self):
        pixels = [(180, 180, 180)] * 900 + [(70, 70, 70)] * 124
        quality = assess_pixels(32, 32, pixels)

        self.assertFalse(quality.ok)
        self.assertEqual(quality.reason, "low_detail_monochrome_or_safety_placeholder")

    def test_accepts_varied_color_image(self):
        pixels = []
        for y in range(32):
            for x in range(32):
                pixels.append(((x * 7) % 256, (y * 9) % 256, ((x + y) * 5) % 256))
        quality = assess_pixels(32, 32, pixels)

        self.assertTrue(quality.ok)
        self.assertEqual(quality.reason, "ok")


if __name__ == "__main__":
    unittest.main()
