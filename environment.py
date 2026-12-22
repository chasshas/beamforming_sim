"""공간·채널 모델과 ESP32 RSSI 기반 4-존 판별."""
import numpy as np
from scipy.ndimage import gaussian_filter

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
    """로그거리 경로손실 (1 m 자유공간 기준). 태그 RSSI, "legacy" 모델, 전시 체험 장면에서 사용."""
    d = np.maximum(d, 0.1)
    lam = cfg.C0 / freq
    return 20 * np.log10(4 * np.pi / lam) + 10 * n * np.log10(d)


def _itu(alpha, beta, gamma):
    # ITU-R P.1238-12 (08/2023) 식 (1): Lb = 10α·log10(d) + β + 10γ·log10(f[GHz])
    return lambda d, f: 10 * alpha * np.log10(d) + beta + 10 * gamma * np.log10(f / 1e9)


def _inh_los(d, f):
    # 3GPP TR 38.901 표 7.4.1-1, InH-Office LOS (1 m ≤ d3D ≤ 150 m)
    return 32.4 + 17.3 * np.log10(d) + 20 * np.log10(f / 1e9)


def _inh_nlos(d, f):
    # 3GPP TR 38.901 표 7.4.1-1, InH-Office NLOS = max(PL_LOS, PL'_NLOS)
    return np.maximum(_inh_los(d, f), 17.3 + 38.3 * np.log10(d) + 24.9 * np.log10(f / 1e9))


# name: (경로손실 함수 (d[m], f[Hz]) → dB, 섀도잉 σ [dB], 섀도잉 상관 거리 [m], 최소 거리 [m], 설명)
# ITU-R P.1238은 상관 거리를 주지 않으므로 같은 실내 사무실의 3GPP 값(LOS 10 m, NLOS 6 m)을 쓴다.
CHANNEL_MODELS = {
    "legacy":          (lambda d, f: path_loss_db(d, f, cfg.PL_EXP), 0.0, 1.5, 0.1,
                        f"이전 버전: 로그거리 n={cfg.PL_EXP}, 섀도잉 없음"),
    "itu_office_los":  (_itu(1.46, 34.62, 2.03), 3.76, 10.0, 1.0,
                        "ITU-R P.1238-12 사무실 LoS (α 1.46, σ 3.76 dB; 권고 거리 2~27 m)"),
    "itu_office_nlos": (_itu(2.46, 29.53, 2.38), 5.04, 6.0, 1.0,
                        "ITU-R P.1238-12 사무실 NLoS (α 2.46, σ 5.04 dB; 권고 거리 4~30 m)"),
    "3gpp_inh_los":    (_inh_los, 3.0, 10.0, 1.0,
                        "3GPP TR 38.901 InH-Office LOS (σ 3 dB, 상관 거리 10 m)"),
    "3gpp_inh_nlos":   (_inh_nlos, 8.03, 6.0, 1.0,
                        "3GPP TR 38.901 InH-Office NLOS (σ 8.03 dB, 상관 거리 6 m)"),
}


def link_loss_db(d, freq=cfg.FREQ, model=None):
    """5.8 GHz(또는 freq) 데이터 링크의 중앙값 경로손실 [dB]. model 기본값은 cfg.CHANNEL_MODEL.
    모델의 최소 거리보다 가까운 곳은 최소 거리 값으로 고정 (3GPP: d3D ≥ 1 m)."""
    fn, _, _, dmin, _ = CHANNEL_MODELS[model or cfg.CHANNEL_MODEL]
    return fn(np.maximum(d, dmin), freq)


def received_power_dbm(x, y, gain_dbi, freq=cfg.FREQ, shadow_db=0.0):
    """중앙값 수신 전력 + 섀도잉(shadow_db, LinkChannel에서 얻음)."""
    return (cfg.TX_POWER_DBM + gain_dbi + cfg.RX_GAIN_DBI
            - link_loss_db(np.hypot(x, y), freq) + shadow_db)


# ---------------- RSSI (태그 → 앵커) ----------------
class ShadowMaps:
    """n개의 정적 섀도잉 지도 (공간 상관 가우시안, 표준편차 sigma)."""

    def __init__(self, rng, n, sigma, corr=None, res=0.1):
        corr = cfg.SHADOW_CORR_M if corr is None else corr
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


class CorrelatedShadow(ShadowMaps):
    """앙상블 기준으로 정규화한 공간 상관 섀도잉 (데이터 링크용).
    ShadowMaps는 지도 하나의 공간 표준편차로 정규화하므로, 상관 거리가 방 크기와 비슷하면
    방 안의 작은 변동이 σ로 부풀려진다. 여기서는 방보다 넓게 생성한 뒤 잘라내고, 가우시안 필터의
    이론적 출력 표준편차로 나눠 위치마다 주변 분포가 N(0, σ²)가 되게 한다.
    자기상관은 exp(−Δ²/d_corr²)로, 거리 d_corr에서 e⁻¹ (3GPP 상관 거리 정의의 e⁻¹ 지점과 맞춤)."""

    def __init__(self, rng, n, sigma, corr, res=0.1):
        self.res = res
        self.xs = np.arange(cfg.ROOM_X[0], cfg.ROOM_X[1] + 1e-9, res)
        self.ys = np.arange(cfg.ROOM_Y[0], cfg.ROOM_Y[1] + 1e-9, res)
        k = corr / 2 / res                       # 필터 σ [격자]: ACF = exp(-Δ²/(4k²))
        pad = int(np.ceil(3 * k))
        shape = (len(self.ys) + 2 * pad, len(self.xs) + 2 * pad)
        norm = 1 / (2 * np.sqrt(np.pi) * k)      # 2D 가우시안 필터를 거친 단위 백색잡음의 표준편차
        self.maps = []
        for _ in range(n):
            if sigma <= 0:
                self.maps.append(np.zeros((len(self.ys), len(self.xs))))
                continue
            s = gaussian_filter(rng.standard_normal(shape), k, mode="constant", truncate=4.0)
            self.maps.append(s[pad:pad + len(self.ys), pad:pad + len(self.xs)] / norm * sigma)


class LinkChannel:
    """5.8 GHz 데이터 링크의 환경 1세트: 위치별 공통 섀도잉 + 버틀러 빔별 다중경로 편차 (둘 다 공간 상관)."""

    def __init__(self, rng, model=None):
        self.model = model or cfg.CHANNEL_MODEL
        _, sigma, corr, _, self.label = CHANNEL_MODELS[self.model]
        self.sigma = sigma * cfg.SHADOW_SCALE
        self.common = CorrelatedShadow(rng, 1, self.sigma, corr)
        self.beam = ShadowMaps(rng, 4, cfg.BEAM_SHADOW_SIGMA_DB)

    def shadow_at(self, x, y):
        """공통 섀도잉 [dB], x와 같은 shape."""
        return self.common.at(x, y)[..., 0]

    def beam_dev_at(self, x, y):
        """버틀러 빔별 편차 [dB], shape (..., 4)."""
        return self.beam.at(x, y)


class RssiField:
    """앵커별 정적 섀도잉 지도(공간 상관) + 샘플마다 변하는 페이딩."""

    def __init__(self, rng):
        self.shadow = ShadowMaps(rng, len(cfg.ANCHORS), cfg.SHADOW_SIGMA_DB)
        self.rng = rng

    def _shadow_at(self, x, y):
        return self.shadow.at(x, y)

    def sample(self, x, y, n_avg=1):
        """위치 (x, y)에서 3개 앵커 RSSI 벡터, n_avg개 샘플 평균. shape (..., 3)."""
        x, y = np.asarray(x, float), np.asarray(y, float)
        d = np.hypot(x[..., None] - cfg.ANCHORS[:, 0], y[..., None] - cfg.ANCHORS[:, 1])
        mean = cfg.TAG_TX_DBM - path_loss_db(d, cfg.TAG_FREQ, cfg.TAG_PL_EXP) + self._shadow_at(x, y)
        noise = self.rng.normal(0, cfg.FADING_SIGMA_DB, mean.shape + (n_avg,)).mean(-1)
        return np.round(mean + noise)          # ESP32 RSSI는 1 dB 정수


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

    def __init__(self, field, clf):
        self.field, self.clf, self.buf = field, clf, []

    def observe(self, x, y):
        self.buf = (self.buf + [self.field.sample(x, y)])[-cfg.RSSI_WINDOW:]
        return self.clf.predict(np.mean(self.buf, axis=0))[0]

    def predict_static(self, x, y):
        return self.clf.predict(self.field.sample(x, y, n_avg=cfg.RSSI_WINDOW))
