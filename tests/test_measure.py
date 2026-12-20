import numpy as np

import channel as ch
import config as cfg
import environment as env
import rooms
import steering as st
from tests.conftest import BASE


def test_ideal_locators_match_baseline():                 # rng 소비 순서 보존
    rng = np.random.default_rng(cfg.RNG_SEED)
    system = st.BeamSystem()
    field = env.RssiField(rng)
    clf = env.ZoneClassifier().fit(field, rng)
    sweep = st.BeamSweep(system, rng)
    _, _, X2, Y2 = env.room_grid(0.2)
    np.testing.assert_array_equal(env.RssiLocator(field, clf).predict_static(X2.ravel(), Y2.ravel()), BASE["pz_rssi"])
    np.testing.assert_array_equal(sweep.predict_static(X2.ravel(), Y2.ravel()), BASE["pz_sweep"])


def test_real_rssi_field_shape_and_wall_effect():
    room = rooms.reference_room()
    f = env.RealRssiField(room, np.random.default_rng(0))
    s = f.sample(np.array([0.0, 1.0]), np.array([5.0, 5.0]))
    assert s.shape == (2, 3) and np.all(np.isfinite(s))


def test_real_rssi_field_sees_obstacle():
    # 앵커 1(-6, 5) 바로 앞에 금속판 → 그 뒤 점의 앵커 1 RSSI 평균이 크게 떨어진다
    room = ch.Room(cfg.WALLS, (ch.Box(-5.0, 4.0, -4.9, 6.0, "metal"),))
    blocked = env.RealRssiField(room, np.random.default_rng(0)).mean(np.array([-3.0]), np.array([5.0]))
    clear = env.RealRssiField(rooms.empty_room(), np.random.default_rng(0)).mean(np.array([-3.0]), np.array([5.0]))
    assert clear[0, 0] - blocked[0, 0] > 6


def test_drop_prob_keeps_buffer_nonempty():
    room = rooms.reference_room()
    rng = np.random.default_rng(0)
    f = env.RealRssiField(room, rng)
    clf = env.ZoneClassifier().fit(f, rng)
    loc = env.RssiLocator(f, clf, drop_prob=1.0, rng=rng)
    z = [loc.observe(1.0, 5.0) for _ in range(5)]
    assert len(loc.buf) == 1 and all(0 <= v <= 3 for v in z)


def test_rssi_observe_accepts_blockers():
    room = rooms.reference_room()
    rng = np.random.default_rng(0)
    f = env.RealRssiField(room, rng)
    clf = env.ZoneClassifier().fit(f, rng)
    loc = env.RssiLocator(f, clf)
    assert 0 <= loc.observe(1.0, 5.0, blockers=ch.Blockers(facing_deg=0.0, people=np.array([[0, 3.0]]))) <= 3


def test_real_sweep_picks_reflection_when_los_blocked():
    # 금속판으로 정면 LOS를 막으면 빔 스윕이 오라클 빔을 고른다
    room = ch.Room(cfg.WALLS, (ch.Box(-1.5, 3.0, 1.5, 3.1, "metal"),))
    system = st.BeamSystem(channel=ch.RealChannel(room, rng=np.random.default_rng(0), diffuse=False))
    sw = st.BeamSweep(system, np.random.default_rng(1))
    best, idx = system.oracle_map("butler", np.array([[0.3]]), np.array([[6.0]]))
    assert sw.observe(0.3, 6.0) == idx[0, 0]
