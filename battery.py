"""Find a phone's battery level in a screenshot. No Discord code in here."""

import re
from dataclasses import dataclass
from typing import Any

import cv2
import numpy as np
from rapidocr import RapidOCR

Image = np.ndarray[Any, np.dtype[np.uint8]]
Pixels = np.ndarray[Any, np.dtype[np.int16]]
Box = tuple[int, int, int, int]  # x, y, width, height

LOW = 20  # percent; the level where phones themselves start warning
WIDTH = 1170  # every image is scaled to this width, so the sizes below are fixed
STRIP = 170  # height of the part that can hold a status bar
CLOCK = re.compile(r"(?<!\d)\d{1,2}[:.]\d{2}(?!\d)")
PERCENT = re.compile(r"(?<!\d)(\d{1,3})\s?%")


@dataclass(frozen=True)
class Battery:
    level: int
    exact: bool  # read from a number, rather than measured from the icon

    @property
    def low(self) -> bool:
        return self.level <= LOW


@dataclass(frozen=True)
class Icon:
    box: Box
    level: int
    colour: str  # red, yellow, green or plain


@dataclass(frozen=True)
class Text:
    text: str
    x: float  # the middle
    y: float
    width: float


class Detector:
    def __init__(self) -> None:
        self.ocr = RapidOCR(
            params={
                "Global.log_level": "error",
                "EngineConfig.onnxruntime.intra_op_num_threads": 4,
                # By default it enlarges the short side to 736, which takes seconds on a wide strip.
                "Det.limit_type": "max",
                "Det.limit_side_len": WIDTH,
            }
        )

    def read(self, data: bytes) -> Battery | None:
        try:
            image = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
        except cv2.error:
            return None
        return None if image is None else self.detect(image.astype(np.uint8))

    def detect(self, image: Image) -> Battery | None:
        strip = status_strip(image)
        if strip is None:
            return None
        texts = self.texts(strip)
        # Every phone shows a clock in its status bar, and few other images have one there.
        clock = next((t for t in texts if CLOCK.search(t.text)), None)
        if clock is None:
            return None
        icons = [icon for icon in find_icons(strip) if beside(icon, clock)]
        if any(icon.colour == "green" for icon in icons):  # charging
            return None

        level = percent(texts, clock.y)
        if level is not None and level <= LOW:
            level = self.reread(strip, clock.y)
        if level is not None:
            return Battery(level, exact=True)
        if not icons:
            return None
        level = self.number(strip, icons[0])
        return Battery(icons[0].level, exact=False) if level is None else Battery(level, exact=True)

    def texts(self, image: Image) -> list[Text]:
        # RapidOCR remembers these switches between calls, so always pass them.
        result: Any = self.ocr(image, use_det=True, use_cls=False)
        if result.boxes is None:
            return []
        return [
            Text(text, float(box[:, 0].mean()), float(box[:, 1].mean()), float(np.ptp(box[:, 0])))
            for box, text in zip(result.boxes, result.txts, strict=True)
        ]

    def reread(self, strip: Image, row: float) -> int | None:
        """Read the percentage again, enlarged. A small "55%" can come out as "5%" the first time."""
        top = max(0, round(row) - 40)
        left = round(WIDTH * 0.55)
        crop = cv2.resize(strip[top : top + 80, left:], None, fx=2, fy=2, interpolation=cv2.INTER_CUBIC)
        texts = [Text(t.text, t.x / 2 + left, t.y / 2 + top, t.width / 2) for t in self.texts(crop.astype(np.uint8))]
        return percent(texts, row)

    def number(self, strip: Image, icon: Icon) -> int | None:
        """Read the number printed inside a battery icon."""
        x, y, w, h = icon.box
        if w < h:  # too narrow for digits
            return None
        crop = cv2.resize(strip[y : y + h, x : x + w], None, fx=3, fy=3, interpolation=cv2.INTER_CUBIC)
        # Drop the colours: the edge of the fill can cut through a digit.
        grey = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
        padded = cv2.copyMakeBorder(grey, 30, 30, 60, 60, cv2.BORDER_REPLICATE)
        result: Any = self.ocr(cv2.cvtColor(padded, cv2.COLOR_GRAY2BGR), use_det=False, use_cls=False)
        if not result.txts or result.scores[0] < 0.7:
            return None
        match = re.fullmatch(r"(\d{1,3})\s?[%+]?", result.txts[0].strip())
        if not match or int(match[1]) > 100:
            return None
        number = int(match[1])
        # A charging bolt can look like one digit. Real single digits come with a red or yellow icon.
        return number if number >= 10 or icon.colour in ("red", "yellow") else None


def beside(icon: Icon, clock: Text) -> bool:
    """Whether an icon is on the clock's row, and not a digit of it. A 0 looks like an empty battery."""
    x, y, w, h = icon.box
    return abs(y + h / 2 - clock.y) <= 30 and abs(x + w / 2 - clock.x) > clock.width / 2


def percent(texts: list[Text], row: float) -> int | None:
    """Find a "15%" on the right of the status bar row."""
    for text in texts:
        match = PERCENT.search(text.text)
        if match and text.x > WIDTH * 0.6 and abs(text.y - row) < 25 and int(match[1]) <= 100:
            return int(match[1])
    return None


def status_strip(image: Image) -> Image | None:
    height, width = image.shape[:2]
    if width < 300 or height < width * 0.03:
        return None
    top = image[: max(1, round(STRIP * width / WIDTH))]
    scale = WIDTH / width
    method = cv2.INTER_AREA if scale < 1 else cv2.INTER_CUBIC
    return cv2.resize(top, (WIDTH, max(1, round(top.shape[0] * scale))), interpolation=method).astype(np.uint8)


def find_icons(strip: Image) -> list[Icon]:
    """Find battery shapes in the right half, rightmost first."""
    half = WIDTH // 2
    right = strip[:, half:]
    icons: dict[Box, Icon] = {}
    # Outlines can be faint and backgrounds uneven, so try several edge strengths.
    for low, high in ((15, 40), (40, 100), (80, 200)):
        channels = [cv2.Canny(right[:, :, c], low, high) for c in range(3)]
        edges = cv2.morphologyEx(np.maximum.reduce(channels), cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
        contours, _ = cv2.findContours(edges, cv2.RETR_LIST, cv2.CHAIN_APPROX_NONE)
        for contour in contours:
            x, y, w, h = cv2.boundingRect(contour)
            sideways = 34 <= w <= 100 and 16 <= h <= 48 and 1.5 <= w / h <= 3
            upright = 16 <= w <= 40 and 26 <= h <= 64 and 1.4 <= h / w <= 2.4
            if not (sideways or upright) or cv2.contourArea(cv2.convexHull(contour)) < 0.8 * w * h:
                continue
            box = (x + half, y, w, h)
            icon = measure(strip, box, sideways)
            if icon:
                icons[box] = icon
    return sorted(icons.values(), key=lambda i: (i.colour == "plain", -i.box[0] - i.box[2], -i.box[2] * i.box[3]))


def measure(strip: Image, box: Box, sideways: bool) -> Icon | None:
    """Measure how much of a battery shape is filled."""
    x, y, w, h = box
    body = strip[y : y + h, x : x + w].astype(np.int16)
    if not sideways:
        body = np.rot90(body, -1)  # the bottom becomes the left
    around = surroundings(strip, box)
    height = body.shape[0]
    # Cut off the terminal: beside it, above and below, there is only background.
    corners = body[[round(height * 0.2), round(height * 0.8)]]
    solid = np.flatnonzero((np.abs(corners[:, :, None] - around).max(axis=3).min(axis=2) > 12).any(axis=0))
    if not solid.size or solid[-1] - solid[0] < 12:
        return None
    rows = body[np.linspace(height * 0.2, height * 0.8, 9).astype(int), solid[0] : solid[-1] + 1]
    width = rows.shape[1]
    colour = fill_colour(rows, around)
    if matches(colour, around):  # nothing is filled here
        return None
    # Digits and rounded corners hide some of the fill, so half the rows is enough.
    same = (np.abs(rows - colour).max(axis=2) < 60).mean(axis=0) >= 0.45
    start = int(np.argmax(same))
    if not same.any() or start > width * 0.2:
        return None
    # Digits can interrupt the fill, so take its last column. Skip the end cap, where the outline is.
    end = int(np.flatnonzero(same[: round(width * 0.88)])[-1]) + 1
    level = round(100 * (end - start) / (width - 2 * start))
    kind = name(colour)
    if kind == "plain" and level < 8:  # more likely an outline than a nearly empty battery
        return None
    return Icon(box, min(level, 100), kind)


def surroundings(strip: Image, box: Box) -> Pixels:
    """Sample the background just above, below and left of a shape."""
    x, y, w, h = box
    bottom = min(y + h + 4, strip.shape[0] - 1)
    points = ((max(y - 4, 0), x + w // 2), (bottom, x + w // 2), (y + h // 2, x - 4))
    return np.array([strip[point] for point in points], dtype=np.int16)


def matches(colour: np.ndarray[Any, np.dtype[np.float64]], around: Pixels) -> bool:
    return contrast(colour, around) < 45


def fill_colour(rows: Pixels, around: Pixels) -> np.ndarray[Any, np.dtype[np.float64]]:
    """Find the colour of the fill, which starts at the left, past any outline and gap."""
    width = rows.shape[1]
    left = np.median(rows[:, 1 : width // 4], axis=0)
    # A nearly empty battery is a sliver, so look for its red or yellow first.
    vivid = left[int(np.argmax(np.ptp(left, axis=1)))]
    if name(vivid) in ("red", "yellow") and not matches(vivid, around):
        return vivid  # type: ignore[no-any-return]
    at = round(width * 0.12)
    inner = np.median(rows[:, at : at + 2], axis=(0, 1))
    # In a shape without an outline, a fill under 12% ends before that column.
    edge = max(left[:at], key=lambda column: contrast(column, around))
    if not matches(inner, around) and contrast(edge, around) > contrast(inner, around) + 45:
        return edge  # type: ignore[no-any-return]
    return inner


def contrast(colour: np.ndarray[Any, np.dtype[np.float64]], around: Pixels) -> float:
    return float(np.abs(around - colour).max(axis=1).min())


def name(bgr: np.ndarray[Any, np.dtype[np.float64]]) -> str:
    hue, saturation, value = cv2.cvtColor(np.uint8([[bgr]]), cv2.COLOR_BGR2HSV)[0, 0]  # type: ignore[call-overload]
    if saturation < 110 or value < 120:
        return "plain"
    if hue <= 10 or hue >= 165:
        return "red"
    if hue <= 34:
        return "yellow"
    return "green" if hue <= 90 else "plain"
