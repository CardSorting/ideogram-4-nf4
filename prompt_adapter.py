import json
import re
from dataclasses import dataclass
from typing import Any, Optional


JSON_SEPARATORS = (",", ":")
MAX_HLD_WORDS = 60
MAX_ELEMENT_WORDS = 80
TEXT_RE = re.compile(r"['\"]([^'\"]{1,160})['\"]")
CONTROL_RE = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")
SPACE_RE = re.compile(r"\s+")
HEX_RE = re.compile(r"^#(?:[0-9a-fA-F]{3}|[0-9a-fA-F]{6})$")


@dataclass(frozen=True)
class PreparedPrompt:
    text: str
    source: str
    warnings: tuple[str, ...]


def prepare_ideogram_prompt(
    prompt: str,
    *,
    width: Optional[int] = None,
    height: Optional[int] = None,
    aspect_ratio: REDACTED_SECRET = None,
    variant: str = "default",
) -> PreparedPrompt:
    """Return a verifier-friendly Ideogram 4 caption string.

    Ideogram 4 accepts plain text, but its docs call out lower quality and
    higher safety false-positive rates outside the structured caption schema.
    This adapter keeps user-supplied JSON captions, but repairs common schema
    drift and compiles plain text into the canonical key order expected by the
    verifier.
    """
    prompt = _clean_text(prompt)
    parsed = _parse_json_object(prompt)
    if parsed is not None and _has_caption_shape(parsed):
        caption = _normalize_caption(parsed, fallback_prompt=prompt)
        if variant != "default":
            caption = _strengthen_caption_for_retry(caption)
        text = _dump_caption(caption)
        source = "json-normalized" if variant == "default" else f"json-normalized-{variant}"
        return PreparedPrompt(text=text, source=source, warnings=tuple(_verify_raw(text)))

    caption = _caption_from_plain_prompt(
        prompt,
        aspect_ratio=_aspect_ratio_from_request(width=width, height=height, aspect_ratio=aspect_ratio),
        variant=variant,
    )
    text = _dump_caption(caption)
    source = "plain-compiled" if variant == "default" else f"plain-compiled-{variant}"
    return PreparedPrompt(text=text, source=source, warnings=tuple(_verify_raw(text)))


def _parse_json_object(value: str) -> Optional[dict[str, Any]]:
    try:
        parsed = json.loads(value)
    except json.JSONDecodeError:
        return None
    return parsed if isinstance(parsed, dict) else None


def _has_caption_shape(value: dict[str, Any]) -> bool:
    known = {"aspect_ratio", "high_level_description", "style_description", "compositional_deconstruction"}
    return any(key in value for key in known)


def _normalize_caption(caption: dict[str, Any], *, fallback_prompt: str) -> dict[str, Any]:
    caption = dict(caption)
    caption.pop("aspect_ratio", None)

    high_level_description = _clean_text(caption.get("high_level_description")) or _clean_text(fallback_prompt)
    high_level_description = _limit_words(high_level_description, MAX_HLD_WORDS)
    style_description = _normalize_style_description(
        caption.get("style_description"),
        prompt=high_level_description,
    )
    compositional_deconstruction = _normalize_composition(
        caption.get("compositional_deconstruction"),
        fallback_prompt=high_level_description,
    )

    return {
        "high_level_description": high_level_description,
        "style_description": style_description,
        "compositional_deconstruction": compositional_deconstruction,
    }


def _caption_from_plain_prompt(prompt: str, *, aspect_ratio: str, variant: str) -> dict[str, Any]:
    medium = _classify_medium(prompt)
    high_level_description = _limit_words(_clean_text(prompt), MAX_HLD_WORDS)
    text_values = _extract_text_spans(prompt)

    background = _background_for_prompt(prompt, medium=medium, variant=variant)
    elements: list[dict[str, Any]] = [
        {
            "type": "obj",
            "bbox": _primary_bbox_for_medium(medium, aspect_ratio=aspect_ratio),
            "desc": _element_desc_for_prompt(prompt, medium=medium),
        }
    ]

    if text_values:
        elements.extend(_text_elements(text_values, aspect_ratio=aspect_ratio))

    return {
        "high_level_description": high_level_description,
        "style_description": _default_style_description(prompt, medium=medium, variant=variant),
        "compositional_deconstruction": {
            "background": background,
            "elements": elements,
        },
    }


def _normalize_style_description(style: Any, *, prompt: str) -> dict[str, Any]:
    if not isinstance(style, dict):
        return _default_style_description(prompt, medium=_classify_medium(prompt))

    medium = _clean_text(style.get("medium")) or _classify_medium(prompt)
    uses_photo = "photo" in style and "art_style" not in style
    if "photo" in style and "art_style" in style:
        uses_photo = medium == "photograph" or _classify_medium(prompt) == "photograph"
    elif "photo" not in style and "art_style" not in style:
        uses_photo = medium == "photograph"

    aesthetics = _clean_text(style.get("aesthetics")) or _default_aesthetics(prompt)
    lighting = _clean_text(style.get("lighting")) or "balanced, readable lighting with clear subject visibility"
    palette = _normalize_palette(style.get("color_palette"), max_colors=16)

    if uses_photo:
        result: dict[str, Any] = {
            "aesthetics": aesthetics,
            "lighting": lighting,
            "photo": _clean_text(style.get("photo")) or "realistic photograph, natural perspective, sharp subject clarity",
            "medium": "photograph",
        }
    else:
        normalized_medium = medium if medium != "photograph" else _classify_medium(prompt, prefer_art=True)
        result = {
            "aesthetics": aesthetics,
            "lighting": lighting,
            "medium": normalized_medium,
            "art_style": _clean_text(style.get("art_style")) or _default_art_style(prompt, normalized_medium),
        }

    if palette:
        result["color_palette"] = palette
    return result


def _normalize_composition(composition: Any, *, fallback_prompt: str) -> dict[str, Any]:
    if not isinstance(composition, dict):
        return {
            "background": _background_for_prompt(fallback_prompt, medium=_classify_medium(fallback_prompt), variant="default"),
            "elements": [
                {
                    "type": "obj",
                    "bbox": [120, 120, 880, 880],
                    "desc": _element_desc_for_prompt(fallback_prompt, medium=_classify_medium(fallback_prompt)),
                }
            ],
        }

    background = _clean_text(composition.get("background")) or _background_for_prompt(
        fallback_prompt, medium=_classify_medium(fallback_prompt), variant="default"
    )
    raw_elements = composition.get("elements")
    normalized_elements = []
    if isinstance(raw_elements, list):
        for element in raw_elements:
            normalized = _normalize_element(element)
            if normalized:
                normalized_elements.append(normalized)

    if not normalized_elements:
        normalized_elements = [
            {
                "type": "obj",
                "bbox": [120, 120, 880, 880],
                "desc": _element_desc_for_prompt(fallback_prompt, medium=_classify_medium(fallback_prompt)),
            }
        ]

    return {
        "background": background,
        "elements": normalized_elements,
    }


def _normalize_element(element: Any) -> Optional[dict[str, Any]]:
    if not isinstance(element, dict):
        return None

    element_type = element.get("type")
    if element_type not in {"obj", "text"}:
        element_type = "text" if "text" in element else "obj"

    bbox = _normalize_bbox(element.get("bbox"))
    palette = _normalize_palette(element.get("color_palette"), max_colors=5)

    if element_type == "text":
        text = _clean_text(element.get("text")) or _clean_text(element.get("desc"))
        if not text:
            return None
        desc = _clean_text(element.get("desc")) or f"Readable text '{text}' integrated into the composition."
        result: dict[str, Any] = {"type": "text"}
        if bbox:
            result["bbox"] = bbox
        result["text"] = text
        result["desc"] = _limit_words(desc, MAX_ELEMENT_WORDS)
    else:
        desc = _clean_text(element.get("desc")) or _clean_text(element.get("text"))
        if not desc:
            return None
        result = {"type": "obj"}
        if bbox:
            result["bbox"] = bbox
        result["desc"] = _limit_words(desc, MAX_ELEMENT_WORDS)

    if palette:
        result["color_palette"] = palette
    return result


def _normalize_bbox(value: Any) -> Optional[list[int]]:
    if not isinstance(value, list) or len(value) != 4:
        return None
    try:
        ymin, xmin, ymax, xmax = [int(round(float(v))) for v in value]
    except (TypeError, ValueError):
        return None

    ymin, ymax = sorted((_clamp(ymin, 0, 1000), _clamp(ymax, 0, 1000)))
    xmin, xmax = sorted((_clamp(xmin, 0, 1000), _clamp(xmax, 0, 1000)))
    if ymin == ymax or xmin == xmax:
        return None
    return [ymin, xmin, ymax, xmax]


def _normalize_palette(value: Any, *, max_colors: int) -> Optional[list[str]]:
    if not isinstance(value, list):
        return None
    colors = []
    for item in value:
        if not isinstance(item, str):
            continue
        item = item.strip()
        if not HEX_RE.match(item):
            continue
        if len(item) == 4:
            item = "#" + "".join(c * 2 for c in item[1:])
        colors.append(item.upper())
        if len(colors) == max_colors:
            break
    return colors or None


def _classify_medium(prompt: str, *, prefer_art: bool = False) -> str:
    text = prompt.lower()
    graphic_markers = ("logo", "poster", "flyer", "business card", "ui", "app icon", "typography", "infographic")
    render_markers = ("3d", "3-d", "render", "cgi", "octane", "blender")
    painting_markers = ("painting", "oil paint", "watercolor", "gouache", "acrylic")
    illustration_markers = ("illustration", "anime", "cartoon", "comic", "vector", "sketch", "pixel art", "line art")
    photo_markers = ("photo", "photograph", "realistic", "portrait", "camera", "lens", "cinematic", "documentary")

    if any(marker in text for marker in graphic_markers):
        return "graphic_design"
    if any(marker in text for marker in render_markers):
        return "3d_render"
    if any(marker in text for marker in painting_markers):
        return "painting"
    if any(marker in text for marker in illustration_markers):
        return "illustration"
    if prefer_art:
        return "illustration"
    if any(marker in text for marker in photo_markers):
        return "photograph"
    return "photograph"


def _default_style_description(prompt: str, *, medium: str, variant: str = "default") -> dict[str, Any]:
    if medium == "photograph":
        return {
            "aesthetics": _default_aesthetics(prompt),
            "lighting": "neutral natural light, clear subject visibility, no empty white washout",
            "photo": "realistic photograph, natural perspective, sharp focus, visible subject texture",
            "medium": "photograph",
        }
    art_style = _default_art_style(prompt, medium)
    if variant != "default":
        art_style = f"{art_style}, visible foreground content, strong figure-ground contrast, no blank canvas"
    return {
        "aesthetics": _default_aesthetics(prompt),
        "lighting": "balanced, readable lighting with strong subject clarity and visible contrast",
        "medium": medium,
        "art_style": art_style,
    }


def _default_aesthetics(prompt: str) -> str:
    if any(word in prompt.lower() for word in ("minimal", "clean", "modern", "product", "logo")):
        return "clean, polished, modern"
    return "clear, coherent, detailed"


def _default_art_style(prompt: str, medium: str) -> str:
    if medium == "graphic_design":
        return "clean graphic design with precise layout and readable typography"
    if medium == "3d_render":
        return "detailed 3D render with realistic materials and coherent geometry"
    if medium == "painting":
        return "painterly composition faithful to the prompt"
    return "detailed digital illustration faithful to the prompt"


def _background_for_prompt(prompt: str, *, medium: str, variant: str) -> str:
    if "transparent background" in prompt.lower():
        return "Transparent background with no surrounding environment."
    retry_suffix = ""
    if variant != "default":
        retry_suffix = " The frame contains visible foreground content with clear contrast against a distinct background surface."
    if medium == "graphic_design":
        return f"Clean off-white designed layout surface with subtle contrast that supports the requested composition: {_limit_words(prompt, 40)}.{retry_suffix}"
    if medium == "photograph":
        return f"Natural environment or surface that supports the scene without distracting from the main subject: {_limit_words(prompt, 40)}.{retry_suffix}"
    return f"Coherent background setting that supports the illustrated scene: {_limit_words(prompt, 40)}.{retry_suffix}"


def _element_desc_for_prompt(prompt: str, *, medium: str) -> str:
    prompt = _limit_words(prompt, MAX_ELEMENT_WORDS)
    if medium == "graphic_design":
        return f"{prompt}. Clean graphic composition with concrete shapes, readable details, and balanced spacing."
    return f"{prompt}. Concrete observable subject details, coherent proportions, and clear visual separation from the background."


def _primary_bbox_for_medium(medium: str, *, aspect_ratio: str) -> list[int]:
    if medium == "graphic_design":
        return [100, 100, 900, 900]
    try:
        width, height = [int(part) for part in aspect_ratio.split(":", 1)]
    except (ValueError, AttributeError):
        width, height = 1, 1
    if width > height:
        return [120, 260, 880, 740]
    if height > width:
        return [120, 160, 880, 840]
    return [120, 120, 880, 880]


def _strengthen_caption_for_retry(caption: dict[str, Any]) -> dict[str, Any]:
    caption = json.loads(_dump_caption(caption))
    style = caption.get("style_description")
    if isinstance(style, dict):
        if "photo" in style:
            style["photo"] = _append_sentence(
                _clean_text(style.get("photo")),
            "Visible subject texture, natural contrast, and balanced exposure.",
            )
        if "art_style" in style:
            style["art_style"] = _append_sentence(
                _clean_text(style.get("art_style")),
            "Visible foreground content, strong figure-ground contrast, and distinct surface detail.",
            )
        style["lighting"] = _append_sentence(
            _clean_text(style.get("lighting")),
            "Clear contrast with visible midtones and highlights.",
        )

    composition = caption.get("compositional_deconstruction")
    if isinstance(composition, dict):
        composition["background"] = _append_sentence(
            _clean_text(composition.get("background")),
            "The image contains visible foreground content, distinct shapes, and clear surface contrast.",
        )
        elements = composition.get("elements")
        if isinstance(elements, list):
            for element in elements:
                if not isinstance(element, dict):
                    continue
                if element.get("type") == "obj" and "bbox" not in element:
                    element["bbox"] = [120, 120, 880, 880]
                if element.get("type") == "obj":
                    element["desc"] = _append_sentence(
                        _clean_text(element.get("desc")),
                        "Clearly visible against the background with concrete color, shape, and texture.",
                    )
                elif element.get("type") == "text":
                    element["desc"] = _append_sentence(
                        _clean_text(element.get("desc")),
                        "High contrast, readable typography.",
                    )
    return _normalize_caption(caption, fallback_prompt=_clean_text(caption.get("high_level_description")))


def _append_sentence(text: str, sentence: str) -> str:
    text = _clean_text(text)
    if not text:
        return sentence
    if sentence.lower() in text.lower():
        return text
    return f"{text.rstrip('.')}. {sentence}"


def _extract_text_spans(prompt: str) -> list[str]:
    seen = set()
    spans = []
    for match in TEXT_RE.finditer(prompt):
        value = _clean_text(match.group(1))
        if value and value not in seen:
            spans.append(value)
            seen.add(value)
    return spans[:8]


def _text_elements(values: list[str], *, aspect_ratio: str) -> list[dict[str, Any]]:
    count = len(values)
    elements = []
    for index, value in enumerate(values):
        top = 120 + index * max(70, min(120, 520 // max(count, 1)))
        left, right = _text_x_bounds(aspect_ratio)
        bbox = [top, left, min(top + 80, 940), right]
        elements.append(
            {
                "type": "text",
                "bbox": bbox,
                "text": value,
                "desc": f"Readable text '{value}' set as a clear typographic element.",
            }
        )
    return elements


def _text_x_bounds(aspect_ratio: str) -> tuple[int, int]:
    try:
        width, height = [int(part) for part in aspect_ratio.split(":", 1)]
    except (ValueError, AttributeError):
        return 160, 840
    if width > height:
        return 240, 760
    if height > width:
        return 120, 880
    return 160, 840


def _aspect_ratio_from_request(
    *,
    width: Optional[int],
    height: Optional[int],
    aspect_ratio: REDACTED_SECRET,
) -> str:
    if aspect_ratio:
        return aspect_ratio
    if width and height:
        divisor = _gcd(width, height)
        return f"{width // divisor}:{height // divisor}"
    return "1:1"


def _verify_raw(raw_text: str) -> list[str]:
    try:
        from ideogram4.caption_verifier import CaptionVerifier
    except Exception:
        return []
    return CaptionVerifier().verify_raw(raw_text)


def _dump_caption(caption: dict[str, Any]) -> str:
    return json.dumps(caption, separators=JSON_SEPARATORS, ensure_ascii=False)


def _clean_text(value: Any) -> str:
    if value is None:
        return ""
    text = str(value).strip()
    text = CONTROL_RE.sub(" ", text)
    return SPACE_RE.sub(" ", text).strip()


def _limit_words(text: str, limit: int) -> str:
    words = text.split()
    if len(words) <= limit:
        return text
    return " ".join(words[:limit]).rstrip(" ,.;:") + "."


def _clamp(value: int, minimum: int, maximum: int) -> int:
    return max(minimum, min(maximum, value))


def _gcd(left: int, right: int) -> int:
    while right:
        left, right = right, left % right
    return left or 1
