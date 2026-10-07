import math

import cv2
import numpy as np
import pytest

from fetovision_core.biometry import (EllipseFit, draw_ellipse, ellipse_perimeter, fit_ellipse,
                                      head_biometry, mask_from_annotation)


def test_perimeter_of_circle_is_exact():
    assert ellipse_perimeter(10, 10) == pytest.approx(2 * math.pi * 10, rel=1e-12)


def test_perimeter_known_ellipse():
    # ellipse a=10, b=5 : périmètre de référence 48.4422...
    assert ellipse_perimeter(10, 5) == pytest.approx(48.4422411, rel=1e-6)


def test_fit_recovers_drawn_ellipse():
    truth = EllipseFit(400, 270, 300, 240, 30)
    mask = draw_ellipse((540, 800), truth)
    fit = fit_ellipse(mask)
    assert fit.semi_major == pytest.approx(150, abs=1.5)
    assert fit.semi_minor == pytest.approx(120, abs=1.5)
    assert fit.perimeter_px == pytest.approx(truth.perimeter_px, rel=0.01)


def test_head_biometry_in_mm():
    truth = EllipseFit(400, 270, 300, 240, 0)
    bio = head_biometry(draw_ellipse((540, 800), truth), pixel_size_mm=0.2)
    assert bio["unit"] == "mm"
    assert bio["hc"] == pytest.approx(truth.perimeter_px * 0.2, rel=0.01)
    assert bio["ofd"] == pytest.approx(60, abs=0.5)
    assert bio["bpd"] == pytest.approx(48, abs=0.5)


def test_empty_mask_gives_none():
    assert head_biometry(np.zeros((100, 100), np.uint8)) is None


def test_mask_from_hc18_style_outline():
    outline = np.zeros((540, 800), np.uint8)
    cv2.ellipse(outline, ((400, 270), (300, 220), 15), 255, 2)
    mask = mask_from_annotation(outline)
    assert mask.max() == 1
    fit = fit_ellipse(mask)
    assert fit.semi_major == pytest.approx(150, abs=2)
    assert fit.semi_minor == pytest.approx(110, abs=2)
