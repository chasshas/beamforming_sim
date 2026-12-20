"""공간·채널 모델과 ESP32 RSSI 기반 4-존 판별."""
import numpy as np
from scipy.ndimage import gaussian_filter

import channel as ch
import config as cfg


# ---------------- 공간 ----------------
def room_grid(res=cfg.GRID_RES):
    xs = np.arange(cfg.ROOM_X[0], cfg.ROOM_X[1] + 1e-9, res)
    ys = np.arange(cfg.ROOM_Y[0], cfg.ROOM_Y[1] + 1e-9, res)
    X, Y = np.meshgrid(xs, ys)
    return xs, ys, X, Y


def azimuth_deg(x, y):
    """AP(원점, +y 방향) 기준 방위각. 오른쪽이 +."""
    return np.degrees(np.arctan2(x, y))


def true_zone(x, y):
    """방위각 섹터로 정의한 실제 존 (0~3, 왼쪽부터)."""
    return np.clip(np.digitize(azimuth_deg(x, y), cfg.ZONE_EDGES_DEG[1:-1]), 0, 3)


# ---------------- 채널 ----------------
def path_loss_db(d, freq=cfg.FREQ, n=cfg.PL_EXP):
    d = np.maximum(d, 0.1)
    lam = cfg.C0 / freq
    return 20 * np.log10(4 * np.pi / lam) + 10 * n * np.log10(d)


def received_power_dbm(x, y, gain_dbi, freq=cfg.FREQ):
    return cfg.TX_POWER_DBM + gain_dbi + cfg.RX_GAIN_DBI - path_loss_db(np.hypot(x, y), freq)


# ---------------- RSSI (태그 → 앵커) ----------------
class ShadowMaps:
    """n개의 정적 섀도잉 지도 (공간 상관 가우시안, 표준편차 sigma)."""

    def __init__(self, rng, n, sigma, corr=cfg.SHADOW_CORR_M, res=0.1):
        self.res = res
        self.xs = np.arange(cfg.ROOM_X[0], cfg.ROOM_X[1] + 1e-9, res)
        self.ys = np.arange(cfg.ROOM_Y[0], cfg.ROOM_Y[1] + 1e-9, res)
        self.maps = []
        for _ in range(n):
            s = gaussian_filter(rng.standard_normal((len(self.ys), len(self.xs))), corr / res)
            self.maps.append(s / s.std() * sigma)

    def at(self, x, y):
        ix = np.clip(np.round((np.asarray(x) - self.xs[0]) / self.res).astype(int), 0, len(self.xs) - 1)
        iy = np.clip(np.round((np.asarray(y) - self.ys[0]) / self.res).astype(int), 0, len(self.ys) - 1)
        return np.stack([s[iy, ix] for s in self.maps], axis=-1)


class RssiField:
    """앵커별 정적 섀도잉 지도(공간 상관) + 샘플마다 변하는 페이딩."""

    def __init__(self, rng):
        self.shadow = ShadowMaps(rng, len(cfg.ANCHORS), cfg.SHADOW_SIGMA_DB)
        self.rng = rng

    def _shadow_at(self, x, y):
        return self.shadow.at(x, y)

    def sample(self, x, y, n_avg=1, blockers=None):
        """위치 (x, y)에서 3개 앵커 RSSI 벡터, n_avg개 샘플 평균. shape (..., 3). (이상 모드: blockers 무시)"""
        x, y = np.asarray(x, float), np.asarray(y, float)
        d = np.hypot(x[..., None] - cfg.ANCHORS[:, 0], y[..., None] - cfg.ANCHORS[:, 1])
        mean = cfg.TAG_TX_DBM - path_loss_db(d, cfg.TAG_FREQ, cfg.TAG_PL_EXP) + self._shadow_at(x, y)
        noise = self.rng.normal(0, cfg.FADING_SIGMA_DB, mean.shape + (n_avg,)).mean(-1)
        return np.round(mean + noise)          # ESP32 RSSI는 1 dB 정수


class RealRssiField(RssiField):
    """현실 채널 위의 앵커 RSSI: 같은 방 기하(장애물 투과, 벽 반사)로 평균을 계산하고,
    모델링 안 된 잡동사니는 작은 남은 섀도잉으로, 순간 변동은 기존 페이딩으로 더한다.
    태그→앵커 링크는 가역성에 따라 앵커를 송신점으로 놓고 계산한다 (0 dBi 안테나)."""

    def __init__(self, room, rng):
        self.channels = [ch.RealChannel(room, cfg.TAG_FREQ, rng, tx_pos=a, diffuse=False)
                         for a in cfg.ANCHORS]
        self.shadow = ShadowMaps(rng, len(cfg.ANCHORS), cfg.REAL_RSSI_RESIDUAL_SHADOW_DB)
        self.rng = rng

    def mean(self, x, y, blockers=None):
        """앵커별 평균 RSSI [dBm] (반올림·페이딩 전), shape (..., 3)."""
        x, y = np.asarray(x, float), np.asarray(y, float)
        out = []
        for c in self.channels:
            p = c.paths(x, y)
            out.append(ch.combine_dbm(c.base_dbm(p, cfg.TAG_TX_DBM, blockers), None, None, None, False))
        return np.stack(out, -1) + self.shadow.at(x, y)

    def sample(self, x, y, n_avg=1, blockers=None):
        mean = self.mean(x, y, blockers)
        noise = self.rng.normal(0, cfg.FADING_SIGMA_DB, mean.shape + (n_avg,)).mean(-1)
        return np.round(mean + noise)


# ---------------- 존 판별 (핑거프린트 k-NN) ----------------
class ZoneClassifier:
    def fit(self, field, rng, n_per_zone=cfg.CALIB_SAMPLES_PER_ZONE):
        """캘리브레이션: 각 존을 걸어다니며 RSSI를 모은다고 가정."""
        x = rng.uniform(*cfg.ROOM_X, 20000)
        y = rng.uniform(*cfg.ROOM_Y, 20000)
        z = true_zone(x, y)
        idx = np.concatenate([np.where(z == zi)[0][:n_per_zone] for zi in range(4)])
        self.X = field.sample(x[idx], y[idx], n_avg=cfg.RSSI_WINDOW * 4)
        self.y = z[idx]
        return self

    def predict(self, rssi):
        rssi = np.atleast_2d(rssi)
        d = np.linalg.norm(rssi[:, None, :] - self.X[None, :, :], axis=-1)
        nn = np.argsort(d, axis=1)[:, :cfg.KNN_K]
        votes = self.y[nn]
        return np.array([np.bincount(v, minlength=4).argmax() for v in votes])


class RssiLocator:
    """방식 A — ESP32 앵커 RSSI: 10 Hz 수집 → 이동평균 → k-NN."""
    name = "RSSI 앵커"
    delay = 0.0

    def __init__(self, field, clf, drop_prob=0.0, rng=None):
        self.field, self.clf, self.buf = field, clf, []
        self.drop_prob, self.rng = drop_prob, rng

    def observe(self, x, y, *, blockers=None):
        # 비콘 샘플 손실: 잃은 샘플은 버퍼에 넣지 않는다 (버퍼가 비었으면 손실 무시). drop_prob=0이면 rng 미사용.
        lost = self.drop_prob > 0 and self.buf and self.rng.random() < self.drop_prob
        if not lost:
            self.buf = (self.buf + [self.field.sample(x, y, blockers=blockers)])[-cfg.RSSI_WINDOW:]
        return self.clf.predict(np.mean(self.buf, axis=0))[0]

    def predict_static(self, x, y):
        return self.clf.predict(self.field.sample(x, y, n_avg=cfg.RSSI_WINDOW))
