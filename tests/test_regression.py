import numpy as np

import channel as ch
import environment as env
import rooms
import steering as st
from tests.conftest import BASE


def test_ideal_coverage_maps_unchanged():
    system = st.BeamSystem()
    _, _, X, Y = env.room_grid()
    for m in st.MODES:
        np.testing.assert_array_equal(system.coverage_map(m, X, Y), BASE[f"cov_{m}"])


def test_ideal_coherent_equals_incoherent():
    system = st.BeamSystem()
    x, y = np.array([1.0, -3.0]), np.array([4.0, 7.0])
    assert np.array_equal(system.rx_power("butler", x, y, 2, coherent=True),
                          system.rx_power("butler", x, y, 2))


def test_real_oracle_beats_or_equals_sector_beam():
    system = st.BeamSystem(channel=ch.RealChannel(rooms.reference_room(), rng=np.random.default_rng(0)))
    _, _, X, Y = env.room_grid(0.5)
    best, idx = system.oracle_map("butler", X, Y)
    cov = system.coverage_map("butler", X, Y)
    ok = ~np.isnan(cov)
    assert np.all(best[ok] >= cov[ok] - 1e-9)
    assert set(np.unique(idx[ok])) <= {0, 1, 2, 3}


def test_real_coverage_masks_inside_box_points():
    system = st.BeamSystem(channel=ch.RealChannel(rooms.reference_room(), rng=np.random.default_rng(0)))
    X, Y = np.array([[-2.5, 0.0]]), np.array([[4.5, 5.0]])      # 첫 점은 기둥 안
    cov = system.coverage_map("butler", X, Y)
    assert np.isnan(cov[0, 0]) and np.isfinite(cov[0, 1])


def test_real_diffuse_requires_rng():
    import pytest
    with pytest.raises(ValueError):
        ch.RealChannel(rooms.reference_room())


def test_combine_coherent_two_equal_paths_in_phase_and_opposite():
    p = np.array([[-50.0, -50.0]])
    inph = ch.combine_dbm(p, np.array([[0.0, 0.0]]), None, None, coherent=True)
    anti = ch.combine_dbm(p, np.array([[0.0, np.pi]]), None, None, coherent=True)
    inc = ch.combine_dbm(p, None, None, None, coherent=False)
    assert np.isclose(inph[0], -50 + 20 * np.log10(2)) and anti[0] < -100 and np.isclose(inc[0], -50 + 10 * np.log10(2))


def test_butler_gain_accepts_state_array():
    system = st.BeamSystem()
    az = np.array([-40.0, 0.0, 40.0])
    st_ = np.array([0, 1, 3])
    assert np.allclose(system.gain("butler", az, st_), [system.gain("butler", a, s) for a, s in zip(az, st_)])
