import numpy as np
import pytest

import channel as ch
import config as cfg


def test_concrete_20cm_transmission_near_3gpp():      # 3GPP 38.901 콘크리트 5+4f ≈ 28 dB @5.8 GHz
    _, T = ch.slab_coefficients("concrete", 0.20, 5.8e9)
    assert 15 <= ch.loss_db(T) <= 35


def test_glass_12mm_transmission_small():              # 3GPP 유리 2+0.2f ≈ 3.2 dB
    _, T = ch.slab_coefficients("glass", 0.012, 5.8e9)
    assert 0.3 <= ch.loss_db(T) <= 6


def test_concrete_reflection_normal_and_grazing():
    R0, _ = ch.slab_coefficients("concrete", 0.20, 5.8e9, 0.0)
    R85, _ = ch.slab_coefficients("concrete", 0.20, 5.8e9, np.radians(85))
    assert 4 <= ch.loss_db(R0) <= 12 and ch.loss_db(R85) < ch.loss_db(R0)


def test_metal_blocks_without_nan():                   # Review Focus 3
    with np.errstate(all="raise"):
        R, T = ch.slab_coefficients("metal", np.array([0.001, 0.5]), 5.8e9)
    assert np.all(np.isfinite(ch.loss_db(T))) and np.all(ch.loss_db(T) >= 60)
    assert np.all(ch.loss_db(R) < 0.5)


def test_slab_vectorized_shapes():
    R, T = ch.slab_coefficients("wood", np.full((3, 4), 0.02), 2.44e9, np.zeros((3, 4)))
    assert R.shape == T.shape == (3, 4)
