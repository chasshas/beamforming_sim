import numpy as np
import pytest

import config as cfg
import rooms


def _box_point_dist(b, p):
    dx = max(b.x0 - p[0], 0, p[0] - b.x1)
    dy = max(b.y0 - p[1], 0, p[1] - b.y1)
    return np.hypot(dx, dy)


def _any_overlap(boxes):
    for i, a in enumerate(boxes):
        for b in boxes[i + 1:]:
            if a.x0 < b.x1 and b.x0 < a.x1 and a.y0 < b.y1 and b.y0 < a.y1:
                return True
    return False


def test_reference_room_matches_config():
    assert len(rooms.reference_room().boxes) == len(cfg.REF_BOXES)


def test_empty_room_has_walls_only():
    r = rooms.empty_room()
    assert r.boxes == () and set(r.walls) == {"left", "right", "back"}


def test_random_room_rules_hold():
    for s in range(200):
        r = rooms.random_room(np.random.default_rng(s))
        assert len(r.boxes) == len(cfg.REF_BOXES)
        for b in r.boxes:
            assert cfg.ROOM_X[0] <= b.x0 < b.x1 <= cfg.ROOM_X[1] and 0 <= b.y0 < b.y1 <= cfg.ROOM_Y[1]
            assert _box_point_dist(b, (0, 0)) >= cfg.LAYOUT_AP_CLEARANCE_M
            assert all(_box_point_dist(b, a) >= cfg.LAYOUT_ANCHOR_CLEARANCE_M for a in cfg.ANCHORS)
        assert not _any_overlap(r.boxes)


def test_random_room_deterministic():
    a, b = (rooms.random_room(np.random.default_rng(5)) for _ in range(2))
    assert a == b


def test_random_room_gives_up():                      # Review Focus 4
    with pytest.raises(RuntimeError):
        rooms.random_room(np.random.default_rng(0), max_tries=0)
