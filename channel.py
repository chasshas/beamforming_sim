"""현실 채널 모델: 재질(ITU-R P.2040 슬래브), 방 기하, 전파 경로(LOS + 벽 1차 반사), 경로 합성,
사람 몸 차단, 잡음·간섭·PHY 속도.

이상 채널(IdealChannel)은 기존 모델(LOS 하나, 경로손실 지수 2.5, 영점 채움 −25 dB)을 그대로 감싼다.
"""
import numpy as np

import config as cfg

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
