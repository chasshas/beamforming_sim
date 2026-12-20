import time

import numpy as np
import pytest

import channel as ch
import environment as env
import rooms
import steering as st
from tests.conftest import BASE


def test_ideal_loop_matches_baseline(ideal_setup):
    system, field, clf, sweep = ideal_setup
    res = st.simulate_closed_loop(system, env.RssiLocator(field, clf))
    sw = st.simulate_closed_loop(system, sweep)
    for m in st.MODES:
        np.testing.assert_array_equal(res["rx"][m], BASE[f"loop_rssi_{m}"])
    np.testing.assert_array_equal(sw["rx"]["butler"], BASE["loop_sweep_butler"])
    np.testing.assert_array_equal(res["est_zone"], BASE["loop_rssi_est"])
    np.testing.assert_array_equal(sw["est_zone"], BASE["loop_sweep_est"])
    np.testing.assert_array_equal(res["servo_angle"], BASE["loop_rssi_servo_angle"])
    assert "sinr" not in res


def _real():
    room = rooms.reference_room()
    system = st.BeamSystem(channel=ch.RealChannel(room, rng=np.random.default_rng(0)))
    return system, st.BeamSweep(system, np.random.default_rng(1))


def test_real_loop_outputs_and_requires_rng():
    system, loc = _real()
    with pytest.raises(ValueError):
        st.simulate_closed_loop(system, loc)
    r = st.simulate_closed_loop(system, loc, crowd=ch.Crowd(np.random.default_rng(2)), rng=np.random.default_rng(3))
    assert set(r["sinr"]) == set(st.MODES) and r["rate"]["butler"].shape == r["t"].shape
    assert np.all(np.isfinite(r["rx"]["butler"])) and r["blocked"].dtype == bool
    assert r["blocked"].any()                      # 2명이 걷는 동안 한 번쯤은 LOS를 가린다


def test_real_loop_fades_faster_than_ideal():
    # 경로 간섭으로 생기는 소규모 페이딩: 5 mm 간격 연속 샘플의 변화가 이상 모드보다 크다
    system, loc = _real()
    r = st.simulate_closed_loop(system, loc, rng=np.random.default_rng(3))
    ideal = st.simulate_closed_loop(st.BeamSystem(), st.BeamSweep(st.BeamSystem(), np.random.default_rng(1)))
    assert np.std(np.diff(r["rx"]["fixed"])) > 5 * np.std(np.diff(ideal["rx"]["fixed"]))


def test_real_loop_runtime_budget():
    system, loc = _real()
    t0 = time.perf_counter()
    st.simulate_closed_loop(system, loc, crowd=ch.Crowd(np.random.default_rng(2)), rng=np.random.default_rng(3))
    assert time.perf_counter() - t0 < 3.0
