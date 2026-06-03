import json
import unittest

from prompt_adapter import prepare_ideogram_prompt


class PromptAdapterTests(unittest.TestCase):
    def test_plain_prompt_compiles_to_structured_caption(self):
        prepared = prepare_ideogram_prompt("A red apple on a white table", width=512, height=512)
        caption = json.loads(prepared.text)

        self.assertEqual(prepared.source, "plain-compiled")
        self.assertEqual(
            list(caption),
            ["high_level_description", "style_description", "compositional_deconstruction"],
        )
        self.assertEqual(
            list(caption["style_description"]),
            ["aesthetics", "lighting", "photo", "medium"],
        )
        self.assertEqual(
            list(caption["compositional_deconstruction"]),
            ["background", "elements"],
        )
        self.assertEqual(caption["compositional_deconstruction"]["elements"][0]["type"], "obj")

    def test_plain_prompt_with_quoted_text_adds_text_element(self):
        prepared = prepare_ideogram_prompt("A clean poster that says 'OPEN NOW'", width=1024, height=1024)
        caption = json.loads(prepared.text)
        elements = caption["compositional_deconstruction"]["elements"]

        self.assertEqual(caption["style_description"]["medium"], "graphic_design")
        self.assertTrue(any(element["type"] == "text" and element["text"] == "OPEN NOW" for element in elements))

    def test_json_caption_is_normalized_to_canonical_order(self):
        raw = {
            "aspect_ratio": "1:1",
            "compositional_deconstruction": {
                "elements": [
                    {
                        "desc": "A ceramic mug on a desk.",
                        "bbox": [900, 900, 100, 100],
                        "type": "obj",
                        "color_palette": ["#fff", "#112233", "bad"],
                    }
                ],
                "background": "A clean desk surface.",
            },
            "style_description": {
                "medium": "photograph",
                "photo": "50mm lens",
                "lighting": "soft daylight",
                "aesthetics": "minimal",
                "unknown": "ignored",
            },
            "high_level_description": "A mug on a desk.",
            "unknown": "ignored",
        }

        prepared = prepare_ideogram_prompt(json.dumps(raw))
        caption = json.loads(prepared.text)
        element = caption["compositional_deconstruction"]["elements"][0]

        self.assertEqual(prepared.source, "json-normalized")
        self.assertNotIn("aspect_ratio", caption)
        self.assertNotIn("unknown", caption)
        self.assertEqual(list(caption["style_description"]), ["aesthetics", "lighting", "photo", "medium"])
        self.assertEqual(list(element), ["type", "bbox", "desc", "color_palette"])
        self.assertEqual(element["bbox"], [100, 100, 900, 900])
        self.assertEqual(element["color_palette"], ["#FFFFFF", "#112233"])

    def test_non_caption_json_falls_back_to_plain_compiler(self):
        prepared = prepare_ideogram_prompt('{"prompt":"A red apple"}')
        caption = json.loads(prepared.text)

        self.assertEqual(prepared.source, "plain-compiled")
        self.assertIn("compositional_deconstruction", caption)

    def test_retry_variant_adds_visible_content_anchors(self):
        prepared = prepare_ideogram_prompt(
            "A clean poster that says 'OPEN NOW' with a red apple icon",
            width=512,
            height=512,
            variant="visible_retry",
        )
        caption = json.loads(prepared.text)
        primary = caption["compositional_deconstruction"]["elements"][0]

        self.assertEqual(prepared.source, "plain-compiled-visible_retry")
        self.assertIn("bbox", primary)
        self.assertIn("visible foreground content", caption["style_description"]["art_style"])
        self.assertIn("clear contrast", caption["compositional_deconstruction"]["background"])


if __name__ == "__main__":
    unittest.main()
