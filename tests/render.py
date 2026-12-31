"""Draw status bars in the styles phones use, at any battery level."""

import cv2
import numpy as np
from PIL import Image as Pil
from PIL import ImageDraw, ImageFont

from battery import Image

Colour = tuple[int, int, int]
FONT = "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"
RED, YELLOW, GREEN = (255, 59, 48), (255, 204, 0), (52, 199, 89)
STYLES = ("ios_icon", "ios_number", "android_upright", "android_percent")


def screenshot(style: str, level: int, dark: bool, width: int = 1170, saver: bool = False, charging: bool = False) -> Image:
    ink: Colour = (255, 255, 255) if dark else (0, 0, 0)
    paper: Colour = (28, 28, 30) if dark else (245, 245, 247)
    faint = blend(ink, paper, 0.4)
    colour = GREEN if charging else YELLOW if saver else RED if level <= 20 else ink
    image = Pil.new("RGB", (1170, 2532), paper)
    draw = ImageDraw.Draw(image)
    draw.text((90, 74), "9:41", ink, ImageFont.truetype(FONT, 44), anchor="lm")
    draw.rectangle((60, 400, 1110, 900), blend(ink, paper, 0.1))
    x, y = 1039, 55
    if style == "ios_icon":
        draw.rounded_rectangle((x, y, x + 69, y + 37), 12, outline=faint, width=3)
        draw.pieslice((x + 68, y + 12, x + 76, y + 25), -90, 90, faint)
        draw.rounded_rectangle((x + 6, y + 6, x + 6 + max(3, 57 * level // 100), y + 31), 6 if level > 20 else 2, colour)
    elif style == "ios_number":
        shape = Pil.new("L", image.size, 0)
        ImageDraw.Draw(shape).rounded_rectangle((x, y, x + 69, y + 37), 12, 255)
        pill = Pil.new("RGB", image.size, faint)
        filled = 70 if level > 20 else max(3, 70 * level // 100)
        ImageDraw.Draw(pill).rectangle((x, y, x + filled - 1, y + 37), colour)
        image.paste(pill, mask=shape)
        draw.pieslice((x + 70, y + 12, x + 78, y + 25), -90, 90, faint)
        text = paper if level > 20 else ink
        draw.text((x + 35, y + 19), str(level), text, ImageFont.truetype(FONT, 28), anchor="mm")
    else:
        x += 20 if style == "android_upright" else -60
        draw.rectangle((x + 8, y, x + 18, y + 5), faint)
        draw.rounded_rectangle((x, y + 4, x + 26, y + 44), 3, faint)
        draw.rectangle((x, y + 44 - max(1, 40 * level // 100), x + 26, y + 44), ink)
        if style == "android_percent":
            draw.text((x + 40, 78), f"{level}%", ink, ImageFont.truetype(FONT, 34), anchor="lm")
    bgr = cv2.cvtColor(np.asarray(image), cv2.COLOR_RGB2BGR)
    return cv2.resize(bgr, (width, 2532 * width // 1170), interpolation=cv2.INTER_AREA).astype(np.uint8)


def blend(top: Colour, under: Colour, amount: float) -> Colour:
    red, green, blue = (round(a * amount + b * (1 - amount)) for a, b in zip(top, under, strict=True))
    return red, green, blue
