"""현실 채널 실험용 방 배치: 기준 사무실(cfg.REF_BOXES)과 규칙 안의 무작위 배치."""
import numpy as np

import config as cfg
from channel import Box, Room


def empty_room():
    return Room(dict(cfg.WALLS), ())


def reference_room():
    return Room(dict(cfg.WALLS), tuple(Box(*b) for b in cfg.REF_BOXES))


def _point_dist(b, p):
    return np.hypot(max(b.x0 - p[0], 0, p[0] - b.x1), max(b.y0 - p[1], 0, p[1] - b.y1))


def _overlaps(a, b):
    return a.x0 < b.x1 and b.x0 < a.x1 and a.y0 < b.y1 and b.y0 < a.y1


def _ok(b, placed):
    return (_point_dist(b, (0.0, 0.0)) >= cfg.LAYOUT_AP_CLEARANCE_M
            and all(_point_dist(b, a) >= cfg.LAYOUT_ANCHOR_CLEARANCE_M for a in cfg.ANCHORS)
            and not any(_overlaps(b, o) for o in placed))


def random_room(rng, max_tries=1000):
    """REF_BOXES와 같은 모양의 상자를 무작위 위치·방향(가로세로 50% 교환)으로 배치한다."""
    m = cfg.LAYOUT_WALL_MARGIN_M
    placed, tries = [], 0
    for x0, y0, x1, y1, mat in cfg.REF_BOXES:
        w, h = x1 - x0, y1 - y0
        while True:
            if tries >= max_tries:
                raise RuntimeError(f"무작위 배치 실패: {max_tries}회 시도 안에 규칙을 만족하지 못함")
            tries += 1
            ww, hh = (h, w) if rng.random() < 0.5 else (w, h)
            bx = rng.uniform(cfg.ROOM_X[0] + m, cfg.ROOM_X[1] - m - ww)
            by = rng.uniform(m, cfg.ROOM_Y[1] - m - hh)
            b = Box(float(bx), float(by), float(bx + ww), float(by + hh), mat)
            if _ok(b, placed):
                placed.append(b)
                break
    return Room(dict(cfg.WALLS), tuple(placed))
