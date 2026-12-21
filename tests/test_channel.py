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


def test_chord_through_box_and_miss():
    b = ch.Box(-1, 4, 1, 6, "concrete")
    assert np.isclose(ch.chord_lengths(np.array([0, 0.]), np.array([0, 10.]), b), 2.0)
    assert ch.chord_lengths(np.array([3, 0.]), np.array([3, 10.]), b) == 0
    assert np.isclose(ch.chord_lengths(np.array([0, 0.]), np.array([0, 5.]), b), 1.0)   # 상자 안에서 끝남


def test_chord_axis_parallel():                       # Review Focus 2
    b = ch.Box(-1, 4, 1, 6, "metal")
    with np.errstate(all="raise"):
        out = ch.chord_lengths(np.array([[-5, 5.], [0, 0.]]), np.array([[5, 5.], [0, 3.]]), b)
    assert np.allclose(out, [2.0, 0.0])


def test_inside_any():                                # Review Focus 1
    room = ch.Room(cfg.WALLS, (ch.Box(-1, 4, 1, 6, "metal"),))
    assert room.inside_any(np.array([0, 3.]), np.array([5, 5.])).tolist() == [True, False]


def test_ideal_paths_single_los():
    p = ch.IdealChannel().paths(np.array([3.0]), np.array([4.0]))
    assert p.length.shape == (1, 1) and np.isclose(p.length[0, 0], 5.0)
    assert np.isclose(p.az_dep[0, 0], np.degrees(np.arctan2(3, 4)))


def test_real_empty_room_los_is_free_space_and_reflection_lengths():
    room = ch.Room(cfg.WALLS, ())
    p = ch.RealChannel(room, diffuse=False).paths(np.array([2.0]), np.array([5.0]))
    assert p.loss_db[0, 0] == 0
    # 영상법: 송신점 (0,0)의 영상은 오른쪽 벽 x=6 → (12, 0), 뒷벽 y=10 → (0, 20)
    assert np.isclose(p.length[0, 2], np.hypot(10, 5)) and np.isclose(p.length[0, 3], np.hypot(2, 15))
    assert np.all(p.loss_db[0, 1:] > 0)                # 반사 손실


def test_pillar_shadow_adds_loss():
    room = ch.Room(cfg.WALLS, (ch.Box(-0.2, 3, 0.2, 3.4, "concrete"),))
    p = ch.RealChannel(room, diffuse=False).paths(np.array([0.0, 2.0]), np.array([6.0, 6.0]))
    assert p.loss_db[0, 0] > 10 and p.loss_db[1, 0] == 0


def test_tx_on_wall_skips_that_reflection():          # 앵커는 벽 위에 있다
    room = ch.Room(cfg.WALLS, ())
    p = ch.RealChannel(room, 2.44e9, diffuse=False, tx_pos=(6.0, 5.0)).paths(np.array([0.0]), np.array([5.0]))
    assert np.isinf(p.loss_db[0, 2]) and np.isfinite(p.loss_db[0, 1])


def test_self_body_blocks_paths_from_behind():
    p = ch.IdealChannel().paths(np.array([0.0]), np.array([5.0]))     # AP는 남쪽(az 180°)에 있음
    assert ch.blockage_loss_db(p, ch.Blockers(facing_deg=0.0))[0, 0] == cfg.BODY_LOSS_DB   # 북쪽을 보면 등 뒤
    assert ch.blockage_loss_db(p, ch.Blockers(facing_deg=180.0))[0, 0] == 0


def test_person_on_path_blocks_once():
    p = ch.IdealChannel().paths(np.array([0.0]), np.array([6.0]))
    people = np.array([[0.05, 3.0], [3.0, 3.0]])
    assert ch.blockage_loss_db(p, ch.Blockers(people=people))[0, 0] == cfg.BODY_LOSS_DB


def test_people_per_position_broadcast():
    p = ch.IdealChannel().paths(np.array([0.0, 0.0]), np.array([6.0, 6.0]))
    people = np.array([[[0.0, 3.0]], [[4.0, 3.0]]])                   # (T=2, K=1, 2)
    assert ch.blockage_loss_db(p, ch.Blockers(people=people))[:, 0].tolist() == [cfg.BODY_LOSS_DB, 0.0]


def test_base_dbm_includes_blockage():
    room = ch.Room(cfg.WALLS, ())
    c = ch.RealChannel(room, diffuse=False)
    p = c.paths(np.array([0.0]), np.array([5.0]))
    d = c.base_dbm(p, 5.0) - c.base_dbm(p, 5.0, ch.Blockers(facing_deg=0.0))
    assert np.isclose(d[0, 0], cfg.BODY_LOSS_DB)


def test_crowd_stays_in_room_and_is_deterministic():
    t = np.linspace(0, 60, 500)
    a = ch.Crowd(np.random.default_rng(1)).positions(t)
    b = ch.Crowd(np.random.default_rng(1)).positions(t)
    assert a.shape == (500, cfg.CROWD_N, 2) and np.array_equal(a, b)
    assert np.all((a[..., 0] >= cfg.ROOM_X[0]) & (a[..., 0] <= cfg.ROOM_X[1]))
    assert np.all((a[..., 1] >= cfg.ROOM_Y[0]) & (a[..., 1] <= cfg.ROOM_Y[1]))


def test_noise_floor_default():
    assert np.isclose(ch.noise_floor_dbm(), -174 + 10 * np.log10(20e6) + 7.0)


def test_phy_rate_steps():
    assert ch.phy_rate_mbps(np.array([0.0, 9.0, 40.0])).tolist() == [0.0, 6.5, 78.0]


def test_sinr_combines_interference_and_noise():
    assert np.isclose(ch.sinr_db(np.array([-60.0]), np.array([-90.0]), -90.0)[0], 30 - 10 * np.log10(2))


def test_interference_through_right_wall_is_attenuated():
    import environment as env
    import rooms
    room = rooms.empty_room()
    i_in = ch.interference_dbm(np.array([5.5]), np.array([5.0]), room)
    fspl_only = cfg.INTERF_EIRP_DBM - env.path_loss_db(3.5, cfg.FREQ, 2.0)
    assert i_in[0] < fspl_only - 10


def test_reflections_never_cross_their_own_wall():
    # 반사점이 부동소수 반올림으로 벽 바깥에 찍혀도 벽 투과 손실이 붙으면 안 된다 (검토 지적 #1)
    import environment as env
    import rooms
    room = rooms.empty_room()
    _, _, X, Y = env.room_grid()
    for freq, tx in [(cfg.FREQ, (0.0, 0.0))] + [(cfg.TAG_FREQ, tuple(a)) for a in cfg.ANCHORS]:
        c = ch.RealChannel(room, freq, diffuse=False, tx_pos=tx)
        p = c.paths(X, Y)
        for j, name in enumerate(ch.WALL_ORDER, start=1):
            if np.all(np.isinf(p.loss_db[..., j])):
                continue                                  # 송신점이 붙어 있는 벽
            k, _ = ch._wall_line(name)
            dv = p.rx - np.where(np.arange(2) == k, 2 * ch._wall_line(name)[1] - np.asarray(tx), np.asarray(tx))
            cos_i = np.abs(dv[..., k]) / np.hypot(dv[..., 0], dv[..., 1])
            R, _ = ch.slab_coefficients(*room.walls[name], freq, np.arccos(np.clip(cos_i, 0, 1)))
            np.testing.assert_allclose(p.loss_db[..., j], ch.loss_db(R), atol=1e-9)
