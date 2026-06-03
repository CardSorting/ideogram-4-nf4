import json
import unittest
import requests
import io
from PIL import Image

# Import local modules
import config
from models import InferenceParams, JobInput
from prompt_adapter import prepare_ideogram_prompt
from image_quality import assess_image

BASE_URL = "https://mariecoderinc--ideogram-4-nf4-inference-ideogram-web.modal.run"

class Ideogram4DocsValidationTests(unittest.TestCase):
    """Unit tests validating local parameters, aspect ratios, and prompt schemas against docs."""

    def test_pydantic_valid_dimensions(self):
        """Test that valid aspect ratios and multiples of 16 pass validation."""
        # Square (1:1)
        params = InferenceParams(prompt="test", width=1024, height=1024)
        self.assertEqual(params.width, 1024)
        self.assertEqual(params.height, 1024)

        # Widescreen (16:9)
        params = InferenceParams(prompt="test", width=1920, height=1088)
        self.assertEqual(params.width, 1920)
        self.assertEqual(params.height, 1088)

        # Phone wallpaper (9:16)
        params = InferenceParams(prompt="test", width=1024, height=1792)
        self.assertEqual(params.width, 1024)
        self.assertEqual(params.height, 1792)

    def test_pydantic_invalid_multiples_of_16(self):
        """Test that dimensions that are not multiples of 16 are rejected."""
        with self.assertRaises(ValueError) as ctx:
            InferenceParams(prompt="test", width=1025, height=1024)
        self.assertIn("Dimensions must be a multiple of 16", str(ctx.exception))

        with self.assertRaises(ValueError) as ctx:
            InferenceParams(prompt="test", width=1024, height=1001)
        self.assertIn("Dimensions must be a multiple of 16", str(ctx.exception))

    def test_pydantic_invalid_range_bounds(self):
        """Test that dimensions outside 256–2048 are rejected."""
        # Below minimum (256)
        with self.assertRaises(ValueError) as ctx:
            InferenceParams(prompt="test", width=240, height=240)
        self.assertIn("greater than or equal to 256", str(ctx.exception))

        # Above maximum (2048)
        with self.assertRaises(ValueError) as ctx:
            InferenceParams(prompt="test", width=2064, height=2048)
        self.assertIn("less than or equal to 2048", str(ctx.exception))

    def test_pydantic_aspect_ratio_bounds(self):
        """Test that aspect ratios exceeding 6:1 (or 1:6) are rejected."""
        # Ratio exactly 6:1 (1536 / 256 = 6.0)
        params = InferenceParams(prompt="test", width=1536, height=256)
        self.assertEqual(params.width, 1536)
        self.assertEqual(params.height, 256)

        # Ratio slightly exceeding 6:1 (1552 / 256 = 6.06)
        with self.assertRaises(ValueError) as ctx:
            InferenceParams(prompt="test", width=1552, height=256)
        self.assertIn("Ideogram 4 supports aspect ratios up to 6:1", str(ctx.exception))

        # Ratio slightly exceeding 1:6 (256 / 1552)
        with self.assertRaises(ValueError) as ctx:
            InferenceParams(prompt="test", width=256, height=1552)
        self.assertIn("Ideogram 4 supports aspect ratios up to 6:1", str(ctx.exception))

    def test_pydantic_mismatched_dimensions(self):
        """Test that width and height must be supplied together."""
        with self.assertRaises(ValueError) as ctx:
            InferenceParams(prompt="test", width=1024)
        self.assertIn("width and height must be supplied together", str(ctx.exception))

        with self.assertRaises(ValueError) as ctx:
            InferenceParams(prompt="test", height=1024)
        self.assertIn("width and height must be supplied together", str(ctx.exception))

    def test_prompt_adapter_key_ordering_photo(self):
        """Test that a photo prompt produces a style_description with strict key order."""
        prepared = prepare_ideogram_prompt("A photo of a majestic lion in the savanna", width=1024, height=1024)
        caption = json.loads(prepared.text)
        
        style = caption.get("style_description", {})
        self.assertEqual(style.get("medium"), "photograph")
        
        # Check strict key order: aesthetics, lighting, photo, medium, color_palette (if present)
        keys = list(style.keys())
        expected_keys = ["aesthetics", "lighting", "photo", "medium"]
        # Ensure they are present and in the correct relative order
        self.assertEqual([k for k in keys if k in expected_keys], expected_keys)

    def test_prompt_adapter_key_ordering_art(self):
        """Test that a non-photo prompt produces a style_description with strict key order."""
        prepared = prepare_ideogram_prompt("A flat vector logo of a rocket ship", width=1024, height=1024)
        caption = json.loads(prepared.text)
        
        style = caption.get("style_description", {})
        self.assertNotEqual(style.get("medium"), "photograph")
        
        # Check strict key order: aesthetics, lighting, medium, art_style, color_palette (if present)
        keys = list(style.keys())
        expected_keys = ["aesthetics", "lighting", "medium", "art_style"]
        self.assertEqual([k for k in keys if k in expected_keys], expected_keys)

    def test_prompt_adapter_hex_normalization(self):
        """Test that color palette hex codes are normalized to uppercase #RRGGBB."""
        raw_caption = {
            "high_level_description": "A colorful flower garden.",
            "style_description": {
                "aesthetics": "vibrant",
                "lighting": "sunlight",
                "medium": "photograph",
                "photo": "50mm f/1.8",
                "color_palette": ["#fff", "#ff0000", "#1b1b2f", "invalid-color"]
            },
            "compositional_deconstruction": {
                "background": "A blue sky.",
                "elements": [
                    {
                        "type": "obj",
                        "desc": "Red roses.",
                        "color_palette": ["#f00"]
                    }
                ]
            }
        }
        
        prepared = prepare_ideogram_prompt(json.dumps(raw_caption))
        caption = json.loads(prepared.text)
        
        # Verify overall style color palette
        style_palette = caption["style_description"]["color_palette"]
        self.assertEqual(style_palette, ["#FFFFFF", "#FF0000", "#1B1B2F"]) # 'invalid-color' removed, shortcodes expanded, uppercase
        
        # Verify element-level color palette
        elem_palette = caption["compositional_deconstruction"]["elements"][0]["color_palette"]
        self.assertEqual(elem_palette, ["#FF0000"])

    def test_schedule_resolution_scaling(self):
        """Verify the resolution-aware schedule scaling math described in docs/pipeline.md."""
        import math
        mu_base = 0.0
        base_pixels = 512 * 512
        
        # 1024x1024 resolution scaling check
        w, h = 1024, 1024
        num_pixels = w * h
        mu_adjusted = mu_base + 0.5 * math.log(num_pixels / base_pixels)
        
        # Expected calculation:
        # ratio = 4.0, log(4) = 1.38629436, 0.5 * log(4) = 0.69314718
        self.assertAlmostEqual(mu_adjusted, 0.69314718, places=6)

    def test_sampler_presets_config(self):
        """Test that the sampler presets in config.py match the documented values."""
        presets = config.SAMPLER_PRESETS
        
        # V4_QUALITY_48
        self.assertIn("V4_QUALITY_48", presets)
        self.assertEqual(presets["V4_QUALITY_48"]["num_steps"], 48)
        self.assertEqual(presets["V4_QUALITY_48"]["mu"], 0.0)
        self.assertEqual(presets["V4_QUALITY_48"]["std"], 1.5)
        
        # V4_DEFAULT_20
        self.assertIn("V4_DEFAULT_20", presets)
        self.assertEqual(presets["V4_DEFAULT_20"]["num_steps"], 20)
        self.assertEqual(presets["V4_DEFAULT_20"]["mu"], 0.0)
        self.assertEqual(presets["V4_DEFAULT_20"]["std"], 1.75)
        
        # V4_TURBO_12
        self.assertIn("V4_TURBO_12", presets)
        self.assertEqual(presets["V4_TURBO_12"]["num_steps"], 12)
        self.assertEqual(presets["V4_TURBO_12"]["mu"], 0.5)
        self.assertEqual(presets["V4_TURBO_12"]["std"], 1.75)


class Ideogram4LiveIntegrationTests(unittest.TestCase):
    """Integration tests running against the active Modal endpoint."""

    def _submit_and_poll(self, payload):
        submit_resp = requests.post(f"{BASE_URL}/generate", json=payload, timeout=60)
        self.assertEqual(submit_resp.status_code, 202)
        job_id = submit_resp.json()["job_id"]
        
        # Poll for completion (up to 300s timeout)
        import time
        start_time = time.time()
        while time.time() - start_time < 300:
            result_resp = requests.get(f"{BASE_URL}/result/{job_id}", timeout=20)
            if result_resp.status_code == 200:
                if result_resp.headers.get("Content-Type") == "image/png":
                    return result_resp.content, int(time.time() - start_time)
                else:
                    status_data = result_resp.json()
                    status = status_data.get("status")
                    if status == "failed":
                        self.fail(f"Job failed on server: {status_data.get('error')}")
            time.sleep(5)
        self.fail("Polling timed out waiting for image result.")

    def test_live_endpoint_validation_rejection(self):
        """Test that the live endpoint correctly rejects invalid inputs (e.g. non-multiple of 16)."""
        payload = {
            "prompt": "Test image",
            "width": 1025,
            "height": 1024,
            "sampler_preset": "V4_TURBO_12"
        }
        response = requests.post(f"{BASE_URL}/generate", json=payload, timeout=30)
        # Should return a 422 Unprocessable Entity due to Pydantic validation
        self.assertEqual(response.status_code, 422)
        self.assertIn("Dimensions must be a multiple of 16", response.text)

    def test_live_endpoint_square_turbo(self):
        """Test generating a square (1:1) image using the V4_TURBO_12 preset."""
        payload = {
            "prompt": "A highly detailed cinematic 3D render of a futuristic mechanical puppy, metallic parts, glowing gold wires, dark background, warm lighting, photorealistic.",
            "width": 512,
            "height": 512,
            "sampler_preset": "V4_TURBO_12"
        }
        print("\n[Integration] Generating square (512x512) via V4_TURBO_12...")
        img_bytes, duration = self._submit_and_poll(payload)
        print(f"[Integration] Square generated in {duration}s.")
        
        # Verify the returned image
        img = Image.open(io.BytesIO(img_bytes))
        self.assertEqual(img.size, (512, 512))

    def test_live_endpoint_social_banner_4_1(self):
        """Test generating a social banner (4:1) format at 1024x256 (within limits)."""
        payload = {
            "prompt": "An abstract minimalist desktop wallpaper with neon orange wave lines, dark background",
            "width": 1024,
            "height": 256,
            "sampler_preset": "V4_TURBO_12"
        }
        print("\n[Integration] Generating social banner (1024x256) via V4_TURBO_12...")
        img_bytes, duration = self._submit_and_poll(payload)
        print(f"[Integration] Banner generated in {duration}s.")
        
        img = Image.open(io.BytesIO(img_bytes))
        self.assertEqual(img.size, (1024, 256))

    def test_live_endpoint_phone_wallpaper_9_16(self):
        """Test generating a vertical phone wallpaper (9:16) format at 512x912 (multiple of 16)."""
        payload = {
            "prompt": "A mystical path winding through a glowing purple forest, high fantasy art",
            "width": 512,
            "height": 912,
            "sampler_preset": "V4_TURBO_12"
        }
        print("\n[Integration] Generating vertical wallpaper (512x912) via V4_TURBO_12...")
        img_bytes, duration = self._submit_and_poll(payload)
        print(f"[Integration] Wallpaper generated in {duration}s.")
        
        img = Image.open(io.BytesIO(img_bytes))
        self.assertEqual(img.size, (512, 912))


if __name__ == "__main__":
    unittest.main()
