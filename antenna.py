"""안테나 모델: 패치 설계/S11, 4x1 배열 방사패턴·이득, 4x4 버틀러 매트릭스."""
import numpy as np
from scipy.integrate import quad
from scipy.special import j0

import config as cfg

C0 = cfg.C0


# =====================================================================
# 1. 마이크로스트립 패치 (전송선 모델, Balanis) + 인셋 피드 + RLC 공진 모델
# =====================================================================
def _eps_eff(er, h, W):
    return (er + 1) / 2 + (er - 1) / 2 * (1 + 12 * h / W) ** -0.5


def _delta_L(er, h, W):
    ee = _eps_eff(er, h, W)
    return 0.412 * h * (ee + 0.3) * (W / h + 0.264) / ((ee - 0.258) * (W / h + 0.8))


def _resonance(L, W, er, h):
    """주어진 물리 치수의 실제 공진 주파수."""
    ee = _eps_eff(er, h, W)
    return C0 / (2 * (L + 2 * _delta_L(er, h, W)) * np.sqrt(ee))


def _edge_resistance(W, L, f):
    k0 = 2 * np.pi * f / C0
    g1 = quad(lambda t: (np.sin(k0 * W / 2 * np.cos(t)) / np.cos(t)) ** 2 * np.sin(t) ** 3,
              0, np.pi, limit=200)[0] / (120 * np.pi ** 2)
    g12 = quad(lambda t: (np.sin(k0 * W / 2 * np.cos(t)) / np.cos(t)) ** 2
               * j0(k0 * L * np.sin(t)) * np.sin(t) ** 3, 0, np.pi, limit=200)[0] / (120 * np.pi ** 2)
    return 1 / (2 * (g1 + g12))


def _q_factors(W, L, er, h, tand, f, sigma=5.8e7):
    lam0 = C0 / f
    bw_rad = 3.77 * (er - 1) / er ** 2 * (W / L) * (h / lam0)   # Jackson-Alexopoulos (VSWR<2)
    q_rad = 1 / (np.sqrt(2) * bw_rad)
    q_d = 1 / tand
    q_c = h * np.sqrt(np.pi * f * 4e-7 * np.pi * sigma)
    q_t = 1 / (1 / q_rad + 1 / q_d + 1 / q_c)
    return q_rad, q_t


def design_patch(sub, f=cfg.FREQ, z0=50.0):
    """기판 sub(dict: er,h,tand)에 대해 f에서 공진하는 패치 치수를 설계."""
    er, h = sub["er"], sub["h"]
    W = C0 / (2 * f) * np.sqrt(2 / (er + 1))
    L = C0 / (2 * f * np.sqrt(_eps_eff(er, h, W))) - 2 * _delta_L(er, h, W)
    r_edge = _edge_resistance(W, L, f)
    y0 = L / np.pi * np.arccos(np.sqrt(z0 / r_edge))           # 인셋 깊이
    q_rad, q_t = _q_factors(W, L, er, h, sub["tand"], f)
    return dict(W=W, L=L, y0=y0, r_edge=r_edge, q_rad=q_rad, q_t=q_t,
                efficiency=q_t / q_rad, sub=sub)


def patch_s11_db(design, freqs, er_actual=None, L=None, z0=50.0):
    """제작된 패치의 S11. er_actual로 기판 유전율 편차, L로 길이 변형을 반영."""
    sub = dict(design["sub"])
    if er_actual is not None:
        sub["er"] = er_actual
    L = design["L"] if L is None else L
    W, h = design["W"], sub["h"]
    f0 = _resonance(L, W, sub["er"], h)
    r0 = _edge_resistance(W, L, f0) * np.cos(np.pi * design["y0"] / L) ** 2
    _, q_t = _q_factors(W, L, sub["er"], h, sub["tand"], f0)
    z = r0 / (1 + 1j * q_t * (freqs / f0 - f0 / freqs))
    gamma = (z - z0) / (z + z0)
    return 20 * np.log10(np.abs(gamma) + 1e-12), f0


# =====================================================================
# 2. 배열 방사 패턴 / 이득
# =====================================================================
def element_positions(n=cfg.N_ELEM, freq=cfg.FREQ, spacing_wl=cfg.SPACING_WL):
    lam = C0 / freq
    return (np.arange(n) - (n - 1) / 2) * spacing_wl * lam


def _array_power(weights, ux, uy, freq, spacing_wl):
    k = 2 * np.pi * freq / C0
    x = element_positions(len(weights), freq, spacing_wl)
    af = np.exp(1j * k * np.multiply.outer(ux, x)) @ weights
    elem = np.clip(uy, 0, None) ** cfg.ELEM_COS_N + 1e-4         # 패치: 전방 반구 위주, 후면 −40 dB
    return np.abs(af) ** 2 * elem


def gain_pattern_dbi(weights, az_deg, efficiency=1.0, loss_db=0.0,
                     freq=cfg.FREQ, spacing_wl=cfg.SPACING_WL, null_fill_db=cfg.NULL_FILL_DB):
    """수평면(방위각 az, 0°=정면) 실이득 [dBi]. 지향성은 3차원 전구면 적분으로 계산."""
    weights = np.asarray(weights, complex)
    th = np.linspace(0, np.pi, 91)
    ph = np.linspace(0, 2 * np.pi, 181)[:-1]
    T, P = np.meshgrid(th, ph, indexing="ij")
    U = _array_power(weights, np.sin(T) * np.cos(P), np.sin(T) * np.sin(P), freq, spacing_wl)
    prad = np.sum(U * np.sin(T)) * (th[1] - th[0]) * (ph[1] - ph[0])
    az = np.radians(az_deg)
    u_h = _array_power(weights, np.sin(az), np.cos(az), freq, spacing_wl)
    if null_fill_db is not None:
        u_h = u_h + U.max() * 10 ** (null_fill_db / 10)        # 실내 산란으로 영점이 메워짐
    return 10 * np.log10(4 * np.pi * u_h / prad * efficiency) - loss_db


def steering_weights(angle_deg, n=cfg.N_ELEM, freq=cfg.FREQ, spacing_wl=cfg.SPACING_WL):
    k = 2 * np.pi * freq / C0
    x = element_positions(n, freq, spacing_wl)
    return np.exp(-1j * k * x * np.sin(np.radians(angle_deg))) / np.sqrt(n)


# =====================================================================
# 3. 4x4 버틀러 매트릭스 (90° 하이브리드 4개 + 크로스오버 2개 + −45° 위상기 2개)
# =====================================================================
def butler_matrix():
    h = np.array([[1, -1j], [-1j, 1]]) / np.sqrt(2)
    H = np.zeros((4, 4), complex)
    H[:2, :2] = h
    H[2:, 2:] = h
    X = np.eye(4)[[0, 2, 1, 3]]                                  # 크로스오버
    P = np.diag(np.exp(-1j * np.pi / 4 * np.array([1, 0, 0, 1])))  # 바깥 라인 −45°
    return X @ H @ P @ X @ H                                     # [출력(소자), 입력(포트)]


def butler_beams(phase_err_deg=None, amp_err_db=None):
    """SP4T로 선택하는 4개 빔의 소자 급전 가중치. 빔 각도 오름차순으로 정렬.
    phase_err_deg / amp_err_db: (4 출력포트) 제작 오차."""
    B = butler_matrix()
    if phase_err_deg is not None or amp_err_db is not None:
        pe = np.zeros(4) if phase_err_deg is None else np.asarray(phase_err_deg)
        ae = np.zeros(4) if amp_err_db is None else np.asarray(amp_err_db)
        B = np.diag(10 ** (ae / 20) * np.exp(1j * np.radians(pe))) @ B
    prog = [np.degrees(np.angle(B[1, p] / B[0, p])) for p in range(4)]   # 포트 간 위상차
    lam = C0 / cfg.FREQ
    d = cfg.SPACING_WL * lam
    angles = [np.degrees(np.arcsin(-np.radians(dp) / (2 * np.pi * d / lam))) for dp in prog]
    order = np.argsort(angles)
    return [B[:, p] for p in order], np.array(angles)[order], np.array(prog)[order]


def nxn_butler_angles(n):
    """N×N 버틀러의 이상적 빔 방향 (28 GHz 확장 분석용)."""
    k = np.arange(1, n + 1)
    return np.degrees(np.arcsin((2 * k - 1 - n) / n))
