"""
Kiểm thử nhanh các module lõi (chạy:  python tests/test_core.py  hoặc  pytest tests).
"""

import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.core import color_conversions as cc            # noqa: E402
from src.core import segmentation as seg                 # noqa: E402
from src.core.channel_analysis import decompose, compute_stats  # noqa: E402


def _random_image(seed=0, size=(64, 80)):
    rng = np.random.default_rng(seed)
    img = rng.integers(0, 256, size + (3,), dtype=np.uint8)
    img[0, :4] = [[0, 0, 0], [255, 255, 255], [128, 128, 128], [255, 0, 0]]  # các ca biên
    return img


def test_round_trip_exact():
    img = _random_image()
    for space in cc.SUPPORTED_SPACES:
        res = cc.round_trip_error(img, space)
        assert res["max_error"] == 0, f"{space}: sai số {res['max_error']}"


def test_known_values():
    px = cc.pixel_in_all_spaces((255, 0, 0))
    assert np.allclose(px["CMY"], (0, 1, 1))
    assert np.allclose(px["CMYK"], (0, 1, 1, 0))
    assert np.allclose(px["HSV"], (0, 1, 1))
    assert np.allclose(cc.pixel_in_all_spaces((0, 0, 0))["CMYK"], (0, 0, 0, 1))
    assert np.allclose(cc.pixel_in_all_spaces((0, 0, 255))["HSV"], (240, 1, 1))


def test_hsv_matches_opencv():
    res = cc.compare_hsv_with_opencv(_random_image(1))
    assert res["max_dh_deg"] < 0.01 and res["max_ds"] < 1e-5 and res["max_dv"] < 1e-5, res


def test_segmentation_hue_wrap():
    img = np.array([[[255, 0, 0], [255, 0, 30], [0, 255, 0]]], dtype=np.uint8)
    mask = seg.segment_hsv(img, seg.HSVThreshold(340, 15, 40, 100, 15, 100))
    assert mask.tolist() == [[True, True, False]]


def test_stats_shapes():
    _, chans = decompose(_random_image(), "CMYK")
    assert len(compute_stats(chans)) == 4


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("OK ", name)
    print("Tất cả kiểm thử đều đạt.")

