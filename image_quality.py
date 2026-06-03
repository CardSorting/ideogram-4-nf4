from dataclasses import dataclass
from typing import Iterable, Sequence, Optional


@dataclass(frozen=True)
class ImageQuality:
    ok: bool
    reason: str
    width: int
    height: int
    mean_luma: float
    luma_stddev: float
    mean_saturation: float
    dominant_pixel_fraction: float
    near_white_fraction: float
    near_black_fraction: float


def assess_image(image) -> ImageQuality:
    """Assess a PIL image for low-information failure modes."""
    rgb = image.convert("RGB")
    width, height = rgb.size
    pix = rgb.load()
    total = width * height
    step = max(total // 65536, 1)
    def pixel_generator():
        for index in range(0, total, step):
            y = index // width
            x = index % width
            yield pix[x, y]
    return assess_pixels(width, height, pixel_generator(), sample_step=1)


def assess_pixels(
    width: int,
    height: int,
    pixels: Iterable[Sequence[int]],
    sample_step: Optional[int] = None,
) -> ImageQuality:
    """Assess RGB pixels without depending on PIL in tests."""
    total = max(width * height, 1)
    if sample_step is None:
        sample_step = max(total // 65536, 1)

    count = 0
    luma_sum = 0.0
    luma_sq_sum = 0.0
    saturation_sum = 0.0
    near_white = 0
    near_black = 0
    buckets: dict[tuple[int, int, int], int] = {}

    for index, pixel in enumerate(pixels):
        if index % sample_step:
            continue
        r, g, b = _rgb(pixel)
        luma = 0.2126 * r + 0.7152 * g + 0.0722 * b
        saturation = max(r, g, b) - min(r, g, b)
        bucket = (r // 8, g // 8, b // 8)

        count += 1
        luma_sum += luma
        luma_sq_sum += luma * luma
        saturation_sum += saturation
        buckets[bucket] = buckets.get(bucket, 0) + 1
        if r >= 245 and g >= 245 and b >= 245:
            near_white += 1
        if r <= 10 and g <= 10 and b <= 10:
            near_black += 1

    if count == 0:
        return ImageQuality(False, "empty_image", width, height, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0)

    mean_luma = luma_sum / count
    variance = max((luma_sq_sum / count) - (mean_luma * mean_luma), 0.0)
    luma_stddev = variance**0.5
    mean_saturation = saturation_sum / count
    dominant_fraction = max(buckets.values()) / count
    near_white_fraction = near_white / count
    near_black_fraction = near_black / count

    reason = _failure_reason(
        mean_luma=mean_luma,
        luma_stddev=luma_stddev,
        mean_saturation=mean_saturation,
        dominant_fraction=dominant_fraction,
        near_white_fraction=near_white_fraction,
        near_black_fraction=near_black_fraction,
    )

    return ImageQuality(
        ok=reason == "ok",
        reason=reason,
        width=width,
        height=height,
        mean_luma=mean_luma,
        luma_stddev=luma_stddev,
        mean_saturation=mean_saturation,
        dominant_pixel_fraction=dominant_fraction,
        near_white_fraction=near_white_fraction,
        near_black_fraction=near_black_fraction,
    )


def _failure_reason(
    *,
    mean_luma: float,
    luma_stddev: float,
    mean_saturation: float,
    dominant_fraction: float,
    near_white_fraction: float,
    near_black_fraction: float,
) -> str:
    if near_white_fraction > 0.985 and luma_stddev < 6.0:
        return "near_blank_white"
    if near_black_fraction > 0.985 and luma_stddev < 6.0:
        return "near_blank_black"
    if dominant_fraction > 0.985 and luma_stddev < 8.0:
        return "near_solid_color"
    if mean_saturation < 6.0 and 90.0 <= mean_luma <= 230.0 and dominant_fraction > 0.82:
        return "low_detail_monochrome_or_safety_placeholder"
    if mean_saturation < 6.0 and 90.0 <= mean_luma <= 230.0 and luma_stddev < 22.0:
        return "low_detail_monochrome_or_safety_placeholder"
    return "ok"


def _rgb(pixel: Sequence[int]) -> tuple[int, int, int]:
    return int(pixel[0]), int(pixel[1]), int(pixel[2])
