from pathlib import Path

import cv2
import numpy as np
import pytest
from render import screenshot

from battery import Detector


@pytest.fixture(scope="module")
def detector() -> Detector:
    return Detector()


def test_real_iphone_without_a_number(detector: Detector) -> None:
    battery = detector.read(Path(__file__).with_name("images").joinpath("ios_icon_red.png").read_bytes())
    assert battery and battery.low and not battery.exact
    assert 12 <= battery.level <= 22


@pytest.mark.parametrize("dark", [True, False])
@pytest.mark.parametrize("style", ["ios_icon", "ios_number", "android_upright", "android_percent"])
@pytest.mark.parametrize("level", [8, 14, 17, 25, 40, 60, 100])
def test_styles(detector: Detector, style: str, level: int, dark: bool) -> None:
    battery = detector.detect(screenshot(style, level, dark))
    assert battery and battery.low == (level <= 20)


@pytest.mark.parametrize(("level", "low"), [(10, True), (60, False)])
def test_low_power_mode_is_judged_by_level(detector: Detector, level: int, low: bool) -> None:
    battery = detector.detect(screenshot("ios_icon", level, dark=True, saver=True))
    assert battery and battery.low == low


def test_charging_phones_are_left_alone(detector: Detector) -> None:
    assert detector.detect(screenshot("ios_icon", 10, dark=True, charging=True)) is None


def test_other_images(detector: Detector) -> None:
    assert detector.detect(np.zeros((900, 1600, 3), np.uint8)) is None
    assert detector.detect(np.random.default_rng(1).integers(0, 255, (1500, 900, 3), np.uint8)) is None
    assert detector.detect(np.zeros((5, 5, 3), np.uint8)) is None


def test_broken_files(detector: Detector) -> None:
    png = cv2.imencode(".png", screenshot("ios_icon", 10, dark=True))[1].tobytes()
    assert detector.read(b"") is None
    assert detector.read(b"not an image") is None
    detector.read(png[: len(png) // 2])  # must not raise
