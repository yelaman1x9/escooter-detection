"""Draw detection boxes onto the uploaded image."""

from __future__ import annotations

from PIL import Image, ImageDraw, ImageFont

from .detector import Detection

# One colour per prompt, so a label keeps the same colour across runs.
PALETTE: tuple[tuple[int, int, int], ...] = (
    (45, 212, 191),   # teal
    (251, 191, 36),   # amber
    (244, 114, 182),  # pink
    (129, 140, 248),  # indigo
    (163, 230, 53),   # lime
)

INK = (12, 16, 23)
_FONT_CANDIDATES = ("DejaVuSans.ttf", "arial.ttf", "Arial.ttf", "segoeui.ttf")


def _font(size: int):
    for name in _FONT_CANDIDATES:
        try:
            return ImageFont.truetype(name, size)
        except OSError:
            continue
    return ImageFont.load_default(size=size)


def annotate(
    image: Image.Image,
    detections: list[Detection],
    prompts: list[str],
) -> Image.Image:
    canvas = image.convert("RGB")
    draw = ImageDraw.Draw(canvas, "RGBA")

    span = max(canvas.width, canvas.height)
    stroke = max(2, round(span * 0.004))
    font = _font(max(13, round(span * 0.022)))
    colour_of = {prompt: PALETTE[i % len(PALETTE)] for i, prompt in enumerate(prompts)}

    # Boxes first, so no box line is drawn over a label chip.
    for det in detections:
        x1, y1, x2, y2 = det.box
        draw.rectangle(
            (x1, y1, x2, y2),
            outline=colour_of.get(det.label, PALETTE[0]) + (255,),
            width=stroke,
        )

    placed: list[tuple[float, float, float, float]] = []
    for det in detections:
        colour = colour_of.get(det.label, PALETTE[0])
        x1, y1, _, _ = det.box

        text = f"{det.label}  {det.confidence:.0%}"
        left, top, right, bottom = draw.textbbox((0, 0), text, font=font)
        pad = max(3, round((bottom - top) * 0.35))
        width, height = right - left + 2 * pad, bottom - top + 2 * pad

        chip = _place(x1, y1, width, height, placed, canvas.height)
        placed.append(chip)

        draw.rectangle(chip, fill=colour + (235,))
        draw.text((chip[0] + pad - left, chip[1] + pad - top), text, font=font, fill=INK)

    return canvas


def _place(
    x: float,
    box_top: float,
    width: float,
    height: float,
    placed: list[tuple[float, float, float, float]],
    limit: float,
) -> tuple[float, float, float, float]:
    """Pick a chip rect near the box that doesn't cover an earlier one."""
    # Above the box reads best; fall back to inside it when there's no headroom.
    top = box_top - height if box_top - height >= 0 else box_top

    for _ in range(12):
        chip = (x, top, x + width, top + height)
        if not any(_overlaps(chip, other) for other in placed) and chip[3] <= limit:
            return chip
        top += height  # nudge down a row and retry

    return (x, box_top, x + width, box_top + height)


def _overlaps(a: tuple[float, ...], b: tuple[float, ...]) -> bool:
    return a[0] < b[2] and b[0] < a[2] and a[1] < b[3] and b[1] < a[3]
