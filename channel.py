"""현실 채널 모델: 재질(ITU-R P.2040 슬래브), 방 기하, 전파 경로(LOS + 벽 1차 반사), 경로 합성,
사람 몸 차단, 잡음·간섭·PHY 속도.

이상 채널(IdealChannel)은 기존 모델(LOS 하나, 경로손실 지수 2.5, 영점 채움 −25 dB)을 그대로 감싼다.
"""
from dataclasses import dataclass
from typing import NamedTuple

import numpy as np

import config as cfg
import environment as env

C0 = cfg.C0


# =====================================================================
# 1. 재질 (ITU-R P.2040 §2, §3.4)
# =====================================================================
def complex_permittivity(material, freq_hz):
    """η = εr' − j·17.98·σ / f_GHz  (P.2040 식 9b)."""
    a, b, c, d = cfg.MATERIALS[material]
    f_ghz = freq_hz / 1e9
    return a * f_ghz ** b - 1j * 17.98 * (c * f_ghz ** d) / f_ghz


def slab_coefficients(material, thickness_m, freq_hz, incidence_rad=0.0):
    """두께가 있는 단일 슬래브의 복소 반사·투과 계수 (R, T), TE 편파 (P.2040 §3.4)."""
    eta = complex_permittivity(material, freq_hz)
    th = np.asarray(incidence_rad, float)
    d = np.asarray(thickness_m, float)
    lam = C0 / freq_hz
    cos_t, sin_t = np.cos(th), np.sin(th)
    with np.errstate(under="ignore"):
        s = np.sqrt(eta - sin_t ** 2 + 0j)               # 주값: Im ≤ 0 → 슬래브 안에서 감쇠
        r1 = (cos_t - s) / (cos_t + s)
        q = 2 * np.pi * d * s / lam
        e1 = np.exp(-1j * q)
        e2 = e1 * e1
        den = 1 - r1 ** 2 * e2
        R = r1 * (1 - e2) / den
        T = (1 - r1 ** 2) * e1 / den
    shape = np.broadcast(th, d).shape
    return np.broadcast_to(R, shape).copy(), np.broadcast_to(T, shape).copy()


def loss_db(coef):
    """계수 → 손실 [dB] (상한 200 dB)."""
    return -20 * np.log10(np.maximum(np.abs(coef), 1e-10))


# =====================================================================
# 2. 방 기하
# =====================================================================
@dataclass(frozen=True)
class Box:
    """축 정렬 직사각형 장애물 (기둥, 칸막이, 캐비닛 등)."""
    x0: float
    y0: float
    x1: float
    y1: float
    material: str


@dataclass(frozen=True)
class Room:
    """경계벽(반사면)과 내부 장애물. walls: {"left"|"right"|"back": (재질, 두께[m])}."""
    walls: dict
    boxes: tuple = ()

    def inside_any(self, x, y):
        x, y = np.asarray(x, float), np.asarray(y, float)
        out = np.zeros(np.broadcast(x, y).shape, bool)
        for b in self.boxes:
            out |= (x > b.x0) & (x < b.x1) & (y > b.y0) & (y < b.y1)
        return out


def _wall_line(name):
    """벽 이름 → (축, 좌표). 축 0 = x = 상수(옆벽), 축 1 = y = 상수(뒷벽)."""
    return {"left": (0, cfg.ROOM_X[0]), "right": (0, cfg.ROOM_X[1]), "back": (1, cfg.ROOM_Y[1])}[name]


WALL_ORDER = ("left", "right", "back")


def chord_lengths(p0, p1, box):
    """선분 p0→p1이 상자 안을 지나는 길이 (Liang–Barsky). p0, p1: (..., 2)."""
    p0, p1 = np.asarray(p0, float), np.asarray(p1, float)
    d = p1 - p0
    t_lo = np.zeros(np.broadcast(p0[..., 0], p1[..., 0]).shape)
    t_hi = np.ones_like(t_lo)
    hit = np.ones_like(t_lo, bool)
    for k, (lo, hi) in enumerate(((box.x0, box.x1), (box.y0, box.y1))):
        dk, pk = d[..., k], p0[..., k]
        zero = dk == 0
        safe = np.where(zero, 1.0, dk)
        t1, t2 = (lo - pk) / safe, (hi - pk) / safe
        t_lo = np.where(zero, t_lo, np.maximum(t_lo, np.minimum(t1, t2)))
        t_hi = np.where(zero, t_hi, np.minimum(t_hi, np.maximum(t1, t2)))
        hit &= ~zero | ((pk > lo) & (pk < hi))
    return np.where(hit, np.clip(t_hi - t_lo, 0, None), 0.0) * np.hypot(d[..., 0], d[..., 1])


def _az(dx, dy):
    """AP 좌표계 방위각 [deg] (+y = 0°, 오른쪽 +)."""
    return np.degrees(np.arctan2(dx, dy))


class Paths(NamedTuple):
    rx: np.ndarray        # (..., 2)
    via: np.ndarray       # (..., P, 2) 반사점 (LOS는 rx)
    az_dep: np.ndarray    # (..., P) 송신점에서의 출발 방위각 [deg]
    arr_az: np.ndarray    # (..., P) 수신점에서 본 파의 도래 방향 [deg]
    length: np.ndarray    # (..., P) [m]
    loss_db: np.ndarray   # (..., P) 자유공간 외 손실 (투과·반사) [dB]
    phase: np.ndarray     # (..., P) [rad]


class IdealChannel:
    """기존 모델: 빈 방, LOS 하나, 경로손실 지수 cfg.PL_EXP, 영점 채움 cfg.NULL_FILL_DB."""
    realistic = False
    room = None
    diffuse_loss_db = None

    def __init__(self, freq=cfg.FREQ):
        self.freq = freq
        self.pl_exp = cfg.PL_EXP
        self.null_fill_db = cfg.NULL_FILL_DB
        self.tx_pos = np.array([0.0, 0.0])

    def paths(self, x, y):
        x, y = np.asarray(x, float), np.asarray(y, float)
        x, y = np.broadcast_arrays(x, y)
        rx = np.stack([x, y], -1)
        dx, dy = x - self.tx_pos[0], y - self.tx_pos[1]
        z = np.zeros(x.shape + (1,))
        return Paths(rx, rx[..., None, :], _az(dx, dy)[..., None], _az(-dx, -dy)[..., None],
                     np.hypot(dx, dy)[..., None], z, z.copy())

    def base_dbm(self, paths, tx_dbm, blockers=None):
        return _base_dbm(self, paths, tx_dbm, blockers)

    def diffuse_field(self, x, y):
        return np.zeros(np.broadcast(np.asarray(x), np.asarray(y)).shape, complex)

    def diffuse_dbm(self, paths, tx_dbm, mean_gain_dbi):
        return None


class RealChannel:
    """장애물 투과 + 경계벽 1차 반사(영상법) + (선택) 확산 산란."""
    realistic = True

    def __init__(self, room, freq=cfg.FREQ, rng=None, tx_pos=(0.0, 0.0), reflections=True, diffuse=True):
        if diffuse and rng is None:
            raise ValueError("diffuse=True에는 rng가 필요합니다")
        self.room, self.freq = room, freq
        self.tx_pos = np.asarray(tx_pos, float)
        self.reflections, self.diffuse = reflections, diffuse
        self.pl_exp = cfg.REAL_PL_EXP
        self.null_fill_db = cfg.REAL_NULL_FILL_DB
        self.diffuse_loss_db = cfg.DIFFUSE_LOSS_DB if diffuse else None
        if diffuse:                                      # 확산장: 무작위 방향 평면파 합 (공간적으로 일관된 레일리)
            self._dif_ang = rng.uniform(0, 2 * np.pi, cfg.DIFFUSE_N_WAVES)
            self._dif_phi = rng.uniform(0, 2 * np.pi, cfg.DIFFUSE_N_WAVES)

    def base_dbm(self, paths, tx_dbm, blockers=None):
        return _base_dbm(self, paths, tx_dbm, blockers)

    def diffuse_field(self, x, y):
        """단위 평균 전력 복소 확산장 (위치에 대해 결정적)."""
        x, y = np.asarray(x, float), np.asarray(y, float)
        if not self.diffuse:
            return np.zeros(np.broadcast(x, y).shape, complex)
        k = 2 * np.pi * self.freq / C0
        arg = k * (x[..., None] * np.sin(self._dif_ang) + y[..., None] * np.cos(self._dif_ang)) + self._dif_phi
        return np.exp(1j * arg).sum(-1) / np.sqrt(cfg.DIFFUSE_N_WAVES)

    def diffuse_dbm(self, paths, tx_dbm, mean_gain_dbi):
        """확산 산란 평균 전력: 빔의 전방 평균 이득으로 받고, LOS 거리 자유공간 손실 − DIFFUSE_LOSS_DB."""
        if not self.diffuse:
            return None
        d = paths.length[..., 0]
        return (tx_dbm + mean_gain_dbi + cfg.RX_GAIN_DBI
                - env.path_loss_db(d, self.freq, self.pl_exp) - self.diffuse_loss_db)

    # ---- 구간 손실 ----
    def _box_loss(self, p0, p1):
        loss = np.zeros(np.broadcast(p0[..., 0], p1[..., 0]).shape)
        for b in self.room.boxes:
            c = chord_lengths(p0, p1, b)
            if np.any(c > 0):
                _, T = slab_coefficients(b.material, np.where(c > 0, c, 1e-3), self.freq)
                loss += np.where(c > 0, loss_db(T), 0.0)
        return loss

    def _wall_crossing_loss(self, p0, p1):
        """구간이 경계벽을 (끝점이 아닌 곳에서) 가로지르면 벽 투과 손실."""
        loss = np.zeros(np.broadcast(p0[..., 0], p1[..., 0]).shape)
        for name in WALL_ORDER:
            if name not in self.room.walls:
                continue
            k, w = _wall_line(name)
            a, b = p0[..., k] - w, p1[..., k] - w
            eps = 1e-9                                       # 끝점이 벽 위(반사점, 벽에 붙은 수신점)면 통과 아님
            cross = (a * b < 0) & (np.abs(a) > eps) & (np.abs(b) > eps)
            if not np.any(cross):
                continue
            o = 1 - k                                        # 벽을 따라가는 축
            span = (0.0, cfg.ROOM_Y[1]) if k == 0 else cfg.ROOM_X
            t = np.where(cross, a / np.where(cross, a - b, 1.0), 0.0)
            along = p0[..., o] + t * (p1[..., o] - p0[..., o])
            cross &= (along >= span[0]) & (along <= span[1])
            d = p1 - p0
            cos_i = np.abs(d[..., k]) / np.maximum(np.hypot(d[..., 0], d[..., 1]), 1e-12)
            mat, th = self.room.walls[name]
            _, T = slab_coefficients(mat, th, self.freq, np.arccos(np.clip(cos_i, 0, 1)))
            loss += np.where(cross, loss_db(T), 0.0)
        return loss

    def _leg_loss(self, p0, p1):
        return self._box_loss(p0, p1) + self._wall_crossing_loss(p0, p1)

    def paths(self, x, y):
        x, y = np.broadcast_arrays(np.asarray(x, float), np.asarray(y, float))
        rx = np.stack([x, y], -1)
        tx = np.broadcast_to(self.tx_pos, rx.shape)
        lam = C0 / self.freq
        d = rx - tx
        L = np.hypot(d[..., 0], d[..., 1])
        vias, az_dep, arr_az, length, loss, phase = [rx], [_az(d[..., 0], d[..., 1])], [_az(-d[..., 0], -d[..., 1])], [L], \
            [self._leg_loss(tx, rx)], [-2 * np.pi * L / lam]
        if self.reflections:
            for name in WALL_ORDER:
                k, w = _wall_line(name)
                img = tx.copy()
                img[..., k] = 2 * w - tx[..., k]
                dv = rx - img
                Lr = np.hypot(dv[..., 0], dv[..., 1])
                den = dv[..., k]
                t = (w - img[..., k]) / np.where(den == 0, 1.0, den)
                via = img + t[..., None] * dv
                via[..., k] = w                              # 반올림으로 벽 바깥에 찍히지 않도록 벽 위에 고정
                cos_i = np.abs(dv[..., k]) / np.maximum(Lr, 1e-12)
                mat, th = self.room.walls[name]
                R, _ = slab_coefficients(mat, th, self.freq, np.arccos(np.clip(cos_i, 0, 1)))
                lr = loss_db(R) + self._leg_loss(tx, via) + self._leg_loss(via, rx)
                on_wall = abs(self.tx_pos[k] - w) < 0.01
                if on_wall:
                    lr = np.full_like(Lr, np.inf)
                vias.append(via)
                az_dep.append(_az(via[..., 0] - tx[..., 0], via[..., 1] - tx[..., 1]))
                arr_az.append(_az(via[..., 0] - rx[..., 0], via[..., 1] - rx[..., 1]))
                length.append(Lr)
                loss.append(lr)
                phase.append(-2 * np.pi * Lr / lam + np.angle(R))
        return Paths(rx, np.stack(vias, -2), np.stack(az_dep, -1), np.stack(arr_az, -1),
                     np.stack(length, -1), np.stack(loss, -1), np.stack(phase, -1))


# =====================================================================
# 3. 링크 예산과 경로 합성
# =====================================================================
def _base_dbm(channel, paths, tx_dbm, blockers=None):
    """안테나 이득을 뺀 경로별 수신 전력 [dBm] = 송신 + 수신 이득 − 경로손실 − 투과·반사 손실 − 몸 차단."""
    pl = env.path_loss_db(paths.length, channel.freq, channel.pl_exp)
    out = tx_dbm + cfg.RX_GAIN_DBI - pl - paths.loss_db
    if blockers is not None:
        out = out - blockage_loss_db(paths, blockers, channel.tx_pos)
    return out


@dataclass
class Blockers:
    """사람 몸 차단 상태. facing_deg: 사용자 진행 방향(수신점 모양으로 브로드캐스트),
    people: 다른 사람 위치 (K, 2) 또는 수신점마다 (..., K, 2)."""
    facing_deg: object = None
    people: object = None


def _wrap180(a):
    return (np.asarray(a) + 180) % 360 - 180


def _seg_point_dist(a, b, c):
    ab = b - a
    n2 = np.sum(ab * ab, -1)
    t = np.clip(np.sum((c - a) * ab, -1) / np.where(n2 == 0, 1.0, n2), 0, 1)
    return np.hypot(*np.moveaxis(a + t[..., None] * ab - c, -1, 0))


def blockage_loss_db(paths, blockers, tx_pos=(0.0, 0.0)):
    """경로별 사람 몸 차단 손실 [dB] (..., P).
    자기 몸: 진행 방향 뒤쪽 (180 − SELF_BODY_HALF_ANGLE_DEG 초과)에서 오는 경로.
    다른 사람: 경로의 두 구간 중 하나가 사람 원(반지름 PERSON_RADIUS_M)을 지나면 사람마다 한 번."""
    loss = np.zeros(paths.length.shape)
    if blockers.facing_deg is not None:
        diff = _wrap180(paths.arr_az - np.asarray(blockers.facing_deg, float)[..., None])
        loss = loss + np.where(np.abs(diff) > 180 - cfg.SELF_BODY_HALF_ANGLE_DEG, cfg.BODY_LOSS_DB, 0.0)
    if blockers.people is not None:
        ppl = np.asarray(blockers.people, float)[..., None, :, :]           # (..., 1, K, 2)
        via = paths.via[..., :, None, :]                                    # (..., P, 1, 2)
        rx = paths.rx[..., None, None, :]
        tx = np.broadcast_to(np.asarray(tx_pos, float), via.shape)
        rx = np.broadcast_to(rx, via.shape)
        hit = ((_seg_point_dist(tx, via, ppl) < cfg.PERSON_RADIUS_M)
               | (_seg_point_dist(via, rx, ppl) < cfg.PERSON_RADIUS_M))
        loss = loss + hit.sum(-1) * cfg.BODY_LOSS_DB
    return loss


class Crowd:
    """방 안을 지나가는 다른 사람들: 각자 무작위 두 점 사이를 일정 속도로 왕복."""

    def __init__(self, rng, n=cfg.CROWD_N, speed=cfg.CROWD_SPEED):
        lo, hi = np.array([cfg.ROOM_X[0], cfg.ROOM_Y[0]]), np.array([cfg.ROOM_X[1], cfg.ROOM_Y[1]])
        self.a = rng.uniform(lo, hi, (n, 2))
        self.b = rng.uniform(lo, hi, (n, 2))
        self.L = np.maximum(np.hypot(*(self.b - self.a).T), 1e-6)
        self.offset = rng.uniform(0, 2 * self.L)
        self.speed = speed

    def positions(self, t):
        s = (np.asarray(t, float)[:, None] * self.speed + self.offset) % (2 * self.L)
        frac = np.where(s < self.L, s, 2 * self.L - s) / self.L
        return self.a + frac[..., None] * (self.b - self.a)


def combine_dbm(p_dbm, phase, diffuse_dbm, diffuse_field, coherent):
    """경로 전력 (..., P)을 하나로 합성 [dBm]. coherent=False: 전력 합, True: 위상 포함 진폭 합."""
    p_dbm = np.asarray(p_dbm, float)
    if p_dbm.shape[-1] == 1 and diffuse_dbm is None:
        return p_dbm[..., 0]
    with np.errstate(divide="ignore"):
        if coherent:
            a = np.sum(10 ** (p_dbm / 20) * np.exp(1j * phase), -1)
            if diffuse_dbm is not None:
                a = a + 10 ** (np.asarray(diffuse_dbm) / 20) * diffuse_field
            return 20 * np.log10(np.maximum(np.abs(a), 1e-15))
        pw = np.sum(10 ** (p_dbm / 10), -1)
        if diffuse_dbm is not None:
            pw = pw + 10 ** (np.asarray(diffuse_dbm) / 10)
        return 10 * np.log10(np.maximum(pw, 1e-30))


# =====================================================================
# 4. 잡음, 간섭, PHY 속도
# =====================================================================
def noise_floor_dbm(bw_hz=cfg.BW_HZ, nf_db=cfg.RX_NF_DB):
    """열잡음 −174 dBm/Hz + 10·log10(대역폭) + 잡음지수."""
    return -174.0 + 10 * np.log10(bw_hz) + nf_db


def interference_dbm(x, y, room, freq=cfg.FREQ):
    """옆방 같은 채널 AP(cfg.INTERF_POS, 0 dBi)에서 오는 간섭 전력 [dBm]. LOS만, 벽·장애물 투과 손실 포함."""
    c = RealChannel(room, freq, tx_pos=cfg.INTERF_POS, reflections=False, diffuse=False)
    p = c.paths(x, y)
    return c.base_dbm(p, cfg.INTERF_EIRP_DBM)[..., 0]


def sinr_db(p_dbm, i_dbm, n_dbm):
    with np.errstate(divide="ignore"):
        return np.asarray(p_dbm) - 10 * np.log10(10 ** (np.asarray(i_dbm) / 10) + 10 ** (np.asarray(n_dbm) / 10))


def phy_rate_mbps(sinr):
    """SINR → 802.11ac 20 MHz 1SS PHY 속도 [Mbps] (만족하는 가장 높은 MCS, 없으면 0)."""
    need = np.asarray(cfg.MCS_SENS_DBM) - cfg.MCS_REF_NOISE_DBM
    rates = np.concatenate([[0.0], cfg.MCS_RATE_MBPS])
    return rates[np.searchsorted(need, np.asarray(sinr, float), side="right")]
