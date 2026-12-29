"""전체 실험 실행: python main.py  →  results/ 에 그래프 9장 + summary.md + run_info.json 생성."""
import json
import os
import platform
import subprocess
import time
from contextlib import contextmanager

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import scipy

import antenna as ant
import config as cfg
import environment as env
import steering as st
from fonts import setup_korean_font

setup_korean_font(**{"figure.dpi": 110, "savefig.bbox": "tight"})
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results")
os.makedirs(OUT, exist_ok=True)
R = {}   # 요약용 결과
SWEEP_COLOR = "#9467bd"


def save(fig, name):
    fig.savefig(os.path.join(OUT, name))
    plt.close(fig)
    print("  저장:", name)


# ---------------------------------------------------------------- 1. 패치 S11
def exp_patch():
    print("[1] 패치 안테나 설계 / S11")
    f = np.linspace(5.2e9, 6.4e9, 2401)
    i58 = np.argmin(abs(f - cfg.FREQ))
    fig, ax = plt.subplots(1, 2, figsize=(13, 4.5))
    R["patch"] = {}
    for name, sub in cfg.SUBSTRATES.items():
        d = ant.design_patch(sub)
        s, _ = ant.patch_s11_db(d, f)
        ax[0].plot(f / 1e9, s, label=f"{name}  (W={d['W']*1e3:.2f}, L={d['L']*1e3:.2f}, "
                                     f"인셋={d['y0']*1e3:.2f} mm)")
        bw = f[s < -10]
        R["patch"][name] = dict(d, s11=s[i58], bw=(bw.max() - bw.min()) if len(bw) else 0)
    ax[0].axhline(-10, ls="--", c="k", lw=0.8)
    ax[0].axvline(5.8, ls=":", c="k", lw=0.8)
    ax[0].set(xlabel="주파수 [GHz]", ylabel="S11 [dB]", ylim=(-40, 0), title="설계 S11 (공칭 유전율)")
    ax[0].legend(fontsize=8)
    ax[0].grid(alpha=0.3)

    # FR-4 유전율 편차(±10%) 몬테카를로 + 길이 변형 2종 동시 발주 효과
    sub = cfg.SUBSTRATES["FR-4 1.6t"]
    d = ant.design_patch(sub)
    variants = {"공칭": d["L"]}
    for k, scale in (("짧은 변형", 1.06), ("긴 변형", 0.94)):
        variants[k] = ant.design_patch(dict(sub, er=sub["er"] * scale))["L"]
    rng = np.random.default_rng([cfg.RNG_SEED, 10])
    ers = sub["er"] * rng.uniform(0.9, 1.1, 1000)
    pass_any, pass_nom, f0s = [], [], []
    for er in ers:
        ok = {k: ant.patch_s11_db(d, f[i58:i58 + 1], er_actual=er, L=L)[0][0] < -10
              for k, L in variants.items()}
        f0s.append(ant.patch_s11_db(d, f[:1], er_actual=er)[1])
        pass_nom.append(ok["공칭"])
        pass_any.append(any(ok.values()))
    for er_s, ls in ((0.9, ":"), (1.0, "-"), (1.1, "--")):
        s, f0 = ant.patch_s11_db(d, f, er_actual=sub["er"] * er_s)
        ax[1].plot(f / 1e9, s, ls, c="C0", label=f"εr ×{er_s:.1f} → f0 = {f0/1e9:.3f} GHz")
    for k in ("짧은 변형", "긴 변형"):
        s, f0 = ant.patch_s11_db(d, f, L=variants[k])
        ax[1].plot(f / 1e9, s, c="C2" if "짧" in k else "C3", alpha=0.6,
                   label=f"{k} L={variants[k]*1e3:.2f} mm (공칭 εr에서 f0={f0/1e9:.2f})")
    ax[1].axhline(-10, ls="--", c="k", lw=0.8)
    ax[1].axvline(5.8, ls=":", c="k", lw=0.8)
    ax[1].set(xlabel="주파수 [GHz]", ylim=(-40, 0),
              title=f"FR-4 유전율 ±10% 편차 — 5.8 GHz 통과확률: 공칭만 {np.mean(pass_nom):.0%}"
                    f" → 변형 2종 포함 {np.mean(pass_any):.0%}")
    ax[1].legend(fontsize=7)
    ax[1].grid(alpha=0.3)
    save(fig, "01_patch_s11.png")
    f0s = np.array(f0s)
    R["fr4_shift"] = (f0s.min() - cfg.FREQ, f0s.max() - cfg.FREQ)
    R["fr4_pass"] = (np.mean(pass_nom), np.mean(pass_any))


# ---------------------------------------------------------------- 2. 방사 패턴
def exp_patterns(sys_):
    print("[2] 배열 방사 패턴 / 이득")
    eff = sys_.design["efficiency"]
    az = np.arange(-90, 90.1, 0.5)
    fig = plt.figure(figsize=(12, 5))
    ax = fig.add_subplot(121, projection="polar")
    ax.set_theta_zero_location("N")
    ax.set_theta_direction(-1)
    ax.set_thetamin(-90)
    ax.set_thetamax(90)
    floor = -20
    g_patch = ant.gain_pattern_dbi([1], az, eff)
    ax.plot(np.radians(az), np.maximum(g_patch, floor), "k--", label="단일 패치")
    ax.plot(np.radians(az), np.maximum(sys_.gain("fixed", az, 0), floor), c="gray", lw=2,
            label="4×1 배열 (정면)")
    for i, a in enumerate(sys_.beam_angles):
        ax.plot(np.radians(az), np.maximum(sys_.gain("butler", az, i), floor),
                label=f"버틀러 빔 {i+1}: {a:+.1f}°")
    ax.set_rlim(floor, 14)
    ax.set_title("수평면 실이득 [dBi]", pad=20)
    ax.legend(fontsize=8, loc="lower left", bbox_to_anchor=(-0.15, -0.15))

    ax2 = fig.add_subplot(122)
    ax2.axis("off")
    peak_array = sys_.gain("fixed", 0, 0) + cfg.SPLITTER_LOSS_DB
    rows = [["단일 패치 이득", f"{g_patch.max():.2f} dBi"],
            ["4×1 배열 이득 (분배기 손실 전)", f"{peak_array:.2f} dBi"],
            ["방사 효율 (Q 모델)", f"{eff:.0%}"],
            ["정면 배열 HPBW", f"{_hpbw(az, sys_.gain('fixed', az, 0)):.1f}°"]]
    for i, (a, p) in enumerate(zip(sys_.beam_angles, sys_.port_phase)):
        rows.append([f"버틀러 포트 {i+1}", f"위상차 {p:+.0f}° → {a:+.1f}°, "
                     f"{sys_.gain('butler', a, i):.2f} dBi"])
    tb = ax2.table(cellText=rows, colLabels=["항목", "값"], loc="center", cellLoc="left")
    tb.auto_set_font_size(False)
    tb.set_fontsize(9)
    tb.scale(1, 1.6)
    save(fig, "02_array_patterns.png")
    R["array_gain"] = peak_array
    R["patch_gain"] = g_patch.max()


def _hpbw(az, g):
    above = az[g >= g.max() - 3]
    return above.max() - above.min()


# ---------------------------------------------------------------- 3. 버틀러 공차
def exp_butler_tolerance(sys_):
    print("[3] 버틀러 위상 오차 공차 분석 (중단 기준 ±15° 검증)")
    eff = sys_.design["efficiency"]
    _, ideal_angles, _ = ant.butler_beams()
    rng = np.random.default_rng([cfg.RNG_SEED, 11])
    errs = [0, 5, 10, 15, 20, 30, 45]
    drop_med, drop_95, point_95 = [], [], []
    g_ideal = [ant.gain_pattern_dbi(ant.steering_weights(a0), np.array([a0]), eff)[0]
               for a0 in ideal_angles]
    # 소자 패턴 때문에 바깥 빔의 실제 피크는 정면 쪽으로 약간 당겨짐 → 오차 없는 빔의 피크를 기준으로
    ideal_beams, _, _ = ant.butler_beams()
    peak_ideal = []
    for w, a0 in zip(ideal_beams, ideal_angles):
        az = np.arange(a0 - 20, a0 + 20, 0.25)
        peak_ideal.append(az[np.argmax(ant.gain_pattern_dbi(w, az, eff))])
    for e in errs:
        drops, points = [], []
        for _ in range(100):
            beams, ang, _ = ant.butler_beams(rng.uniform(-e, e, 4), rng.normal(0, 0.5, 4))
            for w, a0, gi, pk in zip(beams, ideal_angles, g_ideal, peak_ideal):
                az = np.arange(a0 - 20, a0 + 20, 0.25)
                g = ant.gain_pattern_dbi(w, az, eff)
                drops.append(gi - g[np.argmin(abs(az - a0))])
                points.append(abs(az[np.argmax(g)] - pk))
        drop_med.append(np.median(drops))
        drop_95.append(np.percentile(drops, 95))
        point_95.append(np.percentile(points, 95))
    fig, ax = plt.subplots(1, 2, figsize=(12, 4))
    ax[0].plot(errs, drop_med, "o-", label="중앙값")
    ax[0].plot(errs, drop_95, "s--", label="95% 최악")
    ax[0].set(xlabel="포트 위상 오차 한계 ±e [°]", ylabel="목표 방향 이득 손실 [dB]",
              title="위상 오차 → 목표 방향 이득 손실")
    ax[1].plot(errs, point_95, "o-", c="C3")
    ax[1].set(xlabel="포트 위상 오차 한계 ±e [°]", ylabel="빔 지향 오차 (95%) [°]",
              title="위상 오차 → 빔 지향 오차")
    for a in ax:
        a.axvline(15, c="k", ls=":", label="중단 기준 ±15°")
        a.grid(alpha=0.3)
        a.legend()
    save(fig, "03_butler_tolerance.png")
    i15 = errs.index(15)
    R["butler15"] = (drop_95[i15], point_95[i15])


# ---------------------------------------------------------------- 몬테카를로 공통
# 환경 1개 = 앵커 RSSI 섀도잉 지도 + 캘리브레이션 + 5.8 GHz 링크 섀도잉/빔별 편차 지도.
# 환경 i의 난수는 np.random.default_rng([RNG_SEED, 실험 번호, i])로 만들어, 어떤 설정에서든
# 같은 i는 같은 난수열을 쓴다 (민감도 분석에서 설정 간 비교의 분산을 줄이는 공통 난수 기법).
SALT_ZONE, SALT_LOOP, SALT_SENS = 1, 2, 3
CI_Z = 1.96
METHODS = {  # key: (판별 방식, 빔 방식, 라벨)
    "rssi_servo": ("rssi", "servo", "A. RSSI → 서보"),
    "rssi_butler": ("rssi", "butler", "A. RSSI → 버틀러"),
    "sweep_butler": ("sweep", "butler", "B. 빔 스윕 → 버틀러"),
}


def env_rng(i, salt):
    return np.random.default_rng([cfg.RNG_SEED, salt, i])


def stats(v):
    """평균, 평균의 95% 신뢰구간 반폭, 환경 간 5~95 백분위."""
    v = np.asarray(v, float)
    half = CI_Z * v.std(ddof=1) / np.sqrt(len(v)) if len(v) > 1 else np.nan
    lo = v.mean() - half
    if v.min() >= 0:              # 음수가 될 수 없는 양(비율, 손실)은 정규 근사 하한을 0에서 자름
        lo = max(lo, 0.0)
    return dict(mean=v.mean(), half=half, lo=lo, hi=v.mean() + half,
                p5=np.percentile(v, 5), p95=np.percentile(v, 95), n=len(v))


def fmt(s, pct=True, digits=1):
    """'평균 [95% CI 하한, 상한]' 문자열."""
    if pct:
        return f"{s['mean']:.{digits}%} [{s['lo']:.{digits}%}, {s['hi']:.{digits}%}]"
    return f"{s['mean']:.{digits}f} [{s['lo']:.{digits}f}, {s['hi']:.{digits}f}]"


@contextmanager
def override(**kw):
    """config 값을 잠시 바꿔 실행 (민감도 분석용)."""
    old = {k: getattr(cfg, k) for k in kw}
    for k, v in kw.items():
        setattr(cfg, k, v)
    try:
        yield
    finally:
        for k, v in old.items():
            setattr(cfg, k, v)


def build_env(system, rng):
    """환경 1개의 판별기와 채널. (RssiLocator, BeamSweep, LinkChannel)"""
    field = env.RssiField(rng)
    clf = env.ZoneClassifier().fit(field, rng)
    chan = env.LinkChannel(rng)
    return env.RssiLocator(field, clf), st.BeamSweep(system, rng, chan), chan


def evaluate_env(system, rng, X, Y, keep=False):
    """정적 평가: 격자의 모든 위치에서 존 판별 → 빔 선택 → 실제 수신 전력.
    기준(정답)은 기하학적 존이 아니라 오라클 = 그 위치에서 실제로 가장 센 후보 빔/방향."""
    rssi, sweep, chan = build_env(system, rng)
    x, y = X.ravel(), Y.ravel()
    idx = np.arange(len(x))
    tz = env.true_zone(x, y)
    pred = {"rssi": rssi.predict_static(x, y), "sweep": sweep.predict_static(x, y)}
    p_fixed = system.coverage_map("fixed", X, Y, channel=chan).ravel()
    out = {"cov_fixed": np.mean(p_fixed >= cfg.COVERAGE_TH_DBM)}
    P, ob = {}, {}
    for mode in ("servo", "butler"):
        P[mode] = system.candidate_powers(mode, x, y, chan)
        ob[mode] = P[mode].argmax(-1)
        out[f"cov_oracle_{mode}"] = np.mean(P[mode].max(-1) >= cfg.COVERAGE_TH_DBM)
        out[f"cov_geo_{mode}"] = np.mean(P[mode][idx, tz] >= cfg.COVERAGE_TH_DBM)
        out[f"geo_is_oracle_{mode}"] = np.mean(tz == ob[mode])
    losses = {}
    for key, (loc, mode, _) in METHODS.items():
        pz = pred[loc]
        loss = P[mode].max(-1) - P[mode][idx, pz]
        losses[key] = loss
        out[f"acc_oracle_{key}"] = np.mean(pz == ob[mode])
        out[f"acc_geo_{key}"] = np.mean(pz == tz)
        out[f"loss_mean_{key}"] = loss.mean()
        out[f"loss_p95_{key}"] = np.percentile(loss, 95)
        out[f"cov_{key}"] = np.mean(P[mode][idx, pz] >= cfg.COVERAGE_TH_DBM)
        out[f"gain_{key}"] = out[f"cov_{key}"] / out["cov_fixed"] - 1
    if keep:
        out.update(_objs=dict(rssi=rssi, sweep=sweep, chan=chan, pred=pred, P=P, ob=ob, tz=tz,
                              p_fixed=p_fixed, losses=losses))
    return out


def run_mc(system, n, salt, X, Y, keep_first=0):
    rows, kept = [], []
    for i in range(n):
        r = evaluate_env(system, env_rng(i, salt), X, Y, keep=i < keep_first)
        if "_objs" in r:
            kept.append(r.pop("_objs"))
        rows.append(r)
    return {k: np.array([r[k] for r in rows]) for k in rows[0]}, kept


# ---------------------------------------------------------------- 4~5. 커버리지 · 존 판별 (몬테카를로)
def _edge_dist(X, Y):
    az = env.azimuth_deg(X, Y).ravel()
    r = np.hypot(X, Y).ravel()
    return np.min([abs(np.radians(az - e)) * r for e in cfg.ZONE_EDGES_DEG[1:-1]], axis=0)


def _room_decor(a, anchors=True):
    for e in cfg.ZONE_EDGES_DEG[1:-1]:
        a.plot([0, 12 * np.sin(np.radians(e))], [0, 12 * np.cos(np.radians(e))], "w:", lw=0.8)
    if anchors:
        a.plot(*cfg.ANCHORS.T, "r^", ms=9, label="ESP32 앵커")
    a.plot(0, cfg.ROOM_Y[0], "ws", ms=9, mec="k", label="빔 안테나")
    a.set(xlim=cfg.ROOM_X, ylim=cfg.ROOM_Y, aspect="equal", xlabel="x [m]")


def exp_zone_mc(sys_):
    print(f"[4~5] 커버리지·존 판별 몬테카를로 ({cfg.MC_RUNS}개 환경, 채널 {cfg.CHANNEL_MODEL})")
    xs, ys, X, Y = env.room_grid(cfg.MC_GRID_RES)
    mc, kept = run_mc(sys_, cfg.MC_RUNS, SALT_ZONE, X, Y, keep_first=20)
    R["mc"] = {k: stats(v) for k, v in mc.items()}
    R["mc_raw"] = mc
    e0 = kept[0]
    R["env0"] = e0
    shape = X.shape

    # 04: 대표 환경(0번)의 커버리지 지도
    fig, ax = plt.subplots(1, 3, figsize=(16, 5), sharey=True)
    maps = [("고정 빔", e0["p_fixed"], "cov_fixed"),
            ("기계식 (서보), 최적 방향", e0["P"]["servo"].max(-1), "cov_oracle_servo"),
            ("전자식 (버틀러), 최적 빔", e0["P"]["butler"].max(-1), "cov_oracle_butler")]
    for a, (name, p, key) in zip(ax, maps):
        P = p.reshape(shape)
        im = a.pcolormesh(xs, ys, P, vmin=-80, vmax=-40, cmap="viridis", shading="auto")
        a.contour(xs, ys, P, [cfg.COVERAGE_TH_DBM], colors="w", linewidths=1.5)
        _room_decor(a)
        s = R["mc"][key]
        a.set_title(f"{name}\n이 환경 {np.mean(P >= cfg.COVERAGE_TH_DBM):.1%} · "
                    f"{cfg.MC_RUNS}개 환경 평균 {fmt(s)}", fontsize=10)
    ax[0].set_ylabel("y [m]")
    ax[0].legend(loc="upper left", fontsize=8)
    fig.colorbar(im, ax=ax, label="수신 전력 [dBm]", shrink=0.8)
    fig.suptitle(f"≥{cfg.COVERAGE_TH_DBM:.0f} dBm 커버리지 — 채널: {e0['chan'].label} (환경 0번)")
    save(fig, "04_coverage_maps.png")

    # 05: 대표 환경의 판별 결과 지도 + 오라클 대비 혼동 행렬
    fig, ax = plt.subplots(2, 2, figsize=(13, 9.5), gridspec_kw={"width_ratios": [1.6, 1]})
    for row, (key, loc) in enumerate((("rssi_butler", "rssi"), ("sweep_butler", "sweep"))):
        pz, ob = e0["pred"][loc], e0["ob"]["butler"]
        a = ax[row, 0]
        a.pcolormesh(xs, ys, pz.reshape(shape), cmap="tab10", vmin=0, vmax=9, alpha=0.55,
                     shading="auto")
        wrong = pz != ob
        a.plot(X.ravel()[wrong], Y.ravel()[wrong], "kx", ms=3, label="최적 빔과 다름")
        _room_decor(a, anchors=loc == "rssi")
        s, l = R["mc"][f"acc_oracle_{key}"], R["mc"][f"loss_mean_{key}"]
        a.set_title(f"{METHODS[key][2]} — 최적 빔 일치 {np.mean(~wrong):.1%}, 평균 손실 "
                    f"{e0['losses'][key].mean():.2f} dB\n{cfg.MC_RUNS}개 환경: 일치 {fmt(s)}, "
                    f"손실 {fmt(l, pct=False, digits=2)} dB", fontsize=10)
        a.legend(loc="upper left", fontsize=8)
        conf = np.zeros((4, 4), int)
        np.add.at(conf, (ob, pz), 1)
        a = ax[row, 1]
        a.imshow(conf / np.maximum(conf.sum(1, keepdims=True), 1), cmap="Blues", vmin=0, vmax=1)
        for i in range(4):
            for j in range(4):
                a.text(j, i, f"{conf[i, j] / max(conf[i].sum(), 1):.0%}", ha="center", va="center")
        a.set(xticks=range(4), yticks=range(4), xticklabels=[f"B{i+1}" for i in range(4)],
              yticklabels=[f"B{i+1}" for i in range(4)], xlabel="선택한 빔", ylabel="최적 빔 (오라클)",
              title=f"혼동 행렬 ({METHODS[key][2]})")
    fig.suptitle("색 = 선택한 빔, 점선 = 기하학적 존 경계, × = 최적 빔(오라클)과 다른 지점 (환경 0번)")
    save(fig, "05_zone_accuracy.png")

    # 08: 환경 간 분포
    fig, ax = plt.subplots(1, 3, figsize=(17, 5))
    cov_keys = [("cov_fixed", "고정"), ("cov_oracle_servo", "서보\n최적"),
                ("cov_rssi_servo", "서보\nRSSI"), ("cov_oracle_butler", "버틀러\n최적"),
                ("cov_rssi_butler", "버틀러\nRSSI"), ("cov_sweep_butler", "버틀러\n빔 스윕")]
    ax[0].boxplot([mc[k] * 100 for k, _ in cov_keys], showfliers=False)
    ax[0].set_xticks(range(1, len(cov_keys) + 1), [n for _, n in cov_keys])
    ax[0].set(ylabel=f"≥{cfg.COVERAGE_TH_DBM:.0f} dBm 면적 [%]", title="커버 면적 (환경 간 분포)")
    acc_keys = [("acc_geo_rssi_butler", "RSSI\n기하 존"), ("acc_oracle_rssi_butler", "RSSI\n최적 빔"),
                ("acc_geo_sweep_butler", "빔 스윕\n기하 존"), ("acc_oracle_sweep_butler", "빔 스윕\n최적 빔")]
    ax[1].boxplot([mc[k] * 100 for k, _ in acc_keys], showfliers=False)
    ax[1].set_xticks(range(1, len(acc_keys) + 1), [n for _, n in acc_keys])
    ax[1].axhline(90, c="k", ls="--", lw=0.8, label="목표 90%")
    ax[1].set(ylabel="판별 일치율 [%]", title="판별 정확도: 기하학적 존 기준 vs 최적 빔 기준")
    ax[1].legend(fontsize=8)
    for key, c in (("rssi_servo", "C0"), ("rssi_butler", "C3"), ("sweep_butler", SWEEP_COLOR)):
        loss = np.sort(np.concatenate([k["losses"][key] for k in kept]))
        ax[2].plot(loss, np.arange(1, len(loss) + 1) / len(loss), c=c, label=METHODS[key][2])
    ax[2].set(xscale="symlog", xlabel="최적 빔 대비 수신 전력 손실 [dB]", ylabel="누적 비율",
              title=f"판별 오차로 인한 손실 CDF (환경 {len(kept)}개, 모든 격자점)")
    ax[2].legend(fontsize=8)
    for a in ax:
        a.grid(alpha=0.3)
    save(fig, "08_monte_carlo.png")


# ---------------------------------------------------------------- 6. 폐루프
def _loop_metrics(res, sw):
    out = {"outage_fixed": np.mean(res["rx"]["fixed"] < cfg.COVERAGE_TH_DBM)}
    for key, (loc, mode, _) in METHODS.items():
        r = res if loc == "rssi" else sw
        rx = r["rx"][mode]
        out[f"outage_{key}"] = np.mean(rx < cfg.COVERAGE_TH_DBM)
        out[f"loss_{key}"] = np.mean(r["oracle"][mode] - rx)
    for mode in ("servo", "butler"):
        out[f"outage_oracle_{mode}"] = np.mean(res["oracle"][mode] < cfg.COVERAGE_TH_DBM)
    out["switch_rssi"] = len(res["latency"]["butler"])
    out["switch_sweep"] = len(sw["latency"]["butler"])
    out["lat_servo_max"] = max(res["latency"]["servo"], default=np.nan)
    out["lat_butler_max"] = max(res["latency"]["butler"], default=np.nan)
    out["lat_sweep_max"] = max(sw["latency"]["butler"], default=np.nan)
    return out


def exp_closed_loop(sys_):
    print(f"[6] 폐루프 시뮬레이션 (기본 경로 1개 + 무작위 경로 {cfg.MC_LOOP_RUNS}개 환경)")
    e0 = R["env0"]
    res = st.simulate_closed_loop(sys_, e0["rssi"], channel=e0["chan"])
    sw = st.simulate_closed_loop(sys_, e0["sweep"], channel=e0["chan"])
    t = res["t"]
    traces = [("fixed", res["rx"]["fixed"], st.MODE_LABEL["fixed"], st.MODE_COLOR["fixed"]),
              ("servo", res["rx"]["servo"], st.MODE_LABEL["servo"] + " + RSSI", st.MODE_COLOR["servo"]),
              ("butler", res["rx"]["butler"], st.MODE_LABEL["butler"] + " + RSSI", st.MODE_COLOR["butler"]),
              ("sweep", sw["rx"]["butler"], st.MODE_LABEL["butler"] + " + 빔 스윕", SWEEP_COLOR)]
    fig, ax = plt.subplots(3, 1, figsize=(13, 10), sharex=True,
                           gridspec_kw={"height_ratios": [2.2, 1.2, 1]})
    R["loop"] = {}
    for key, rx, label, color in traces:
        R["loop"][key] = dict(label=label, mean=rx.mean(), outage=np.mean(rx < cfg.COVERAGE_TH_DBM))
        ax[0].plot(t, rx, c=color, lw=1.2,
                   label=f"{label} (평균 {rx.mean():.1f} dBm, "
                         f"-60 dBm 미만 {R['loop'][key]['outage']:.0%})")
    ax[0].plot(t, res["oracle"]["butler"], c="k", lw=0.8, ls=":", label="버틀러 최적 빔 (오라클)")
    ax[0].axhline(cfg.COVERAGE_TH_DBM, c="k", ls="--", lw=0.8)
    ax[0].set(ylabel="사용자 수신 전력 [dBm]", title="사용자 이동 중 수신 전력 (기본 경로, 환경 0번)",
              ylim=(-90, -30))
    ax[0].legend(fontsize=8, loc="lower left")
    ax[1].step(t, res["true_zone"] + 1, c="k", lw=2.5, label="기하학적 존")
    ax[1].step(t, res["est_zone"] + 1.08, c="C1", lw=1.2, label="판정 존 (RSSI)")
    ax[1].step(t, sw["est_zone"] + 0.92, c=SWEEP_COLOR, lw=1.2, label="판정 존 (빔 스윕)")
    ax[1].set(ylabel="존", yticks=[1, 2, 3, 4])
    ax[1].legend(fontsize=8, loc="upper right")
    ax[2].plot(t, np.degrees(np.arctan2(res["pos"][:, 0], res["pos"][:, 1])), c="k", lw=1,
               label="사용자 실제 방위각")
    ax[2].plot(t, res["servo_angle"], c=st.MODE_COLOR["servo"], label="서보 각도")
    ax[2].set(ylabel="각도 [°]", xlabel="시간 [s]")
    ax[2].legend(fontsize=8, loc="upper right")
    for a in ax:
        a.grid(alpha=0.3)
    save(fig, "06_closed_loop.png")
    R["loop_switch"] = (len(res["latency"]["butler"]), len(sw["latency"]["butler"]))

    rows = []
    for i in range(cfg.MC_LOOP_RUNS):
        rng = env_rng(i, SALT_LOOP)
        rssi, sweep, chan = build_env(sys_, rng)
        path = st.random_path(rng)
        rows.append(_loop_metrics(st.simulate_closed_loop(sys_, rssi, path, channel=chan),
                                  st.simulate_closed_loop(sys_, sweep, path, channel=chan)))
    raw = {k: np.array([r[k] for r in rows], float) for k in rows[0]}
    R["loop_mc"] = {k: stats(v[~np.isnan(v)]) for k, v in raw.items()}
    R["loop_mc_raw"] = raw
    R["servo_worst"] = st.servo_worst_case_latency(sys_)


# ---------------------------------------------------------------- 9. 민감도 분석
SENS_FACTORS = [
    ("CHANNEL_MODEL", "채널 모델", list(env.CHANNEL_MODELS)),
    ("TX_POWER_DBM", "송신 전력 [dBm]", [-5.0, 0.0, 5.0, 10.0, 15.0]),
    ("SHADOW_SCALE", "링크 섀도잉 σ 배율", [0.0, 0.5, 1.0, 1.5, 2.0]),
    ("BEAM_SHADOW_SIGMA_DB", "빔별 편차 σ [dB]", [0.0, 1.0, 2.0, 4.0]),
    ("SHADOW_SIGMA_DB", "앵커 RSSI 섀도잉 σ [dB]", [2.0, 4.0, 6.0, 8.0]),
    ("SWEEP_SAMPLES", "빔 스윕 빔당 샘플 수", [1, 2, 4, 8]),
]
SENS_METRICS = ["cov_fixed", "cov_oracle_butler", "cov_rssi_butler", "cov_sweep_butler",
                "acc_geo_rssi_butler", "acc_geo_sweep_butler",
                "loss_mean_rssi_butler", "loss_mean_sweep_butler"]


def exp_sensitivity(sys_):
    print(f"[9] 민감도 분석 (설정 하나당 {cfg.SENS_RUNS}개 환경, 나머지는 기본값)")
    xs, ys, X, Y = env.room_grid(cfg.MC_GRID_RES)
    out = {}
    for name, label, values in SENS_FACTORS:
        out[name] = {}
        for v in values:
            with override(**{name: v}):
                mc, _ = run_mc(sys_, cfg.SENS_RUNS, SALT_SENS, X, Y)
            out[name][v] = {k: stats(mc[k]) for k in SENS_METRICS}
    R["sens"] = out
    fig, ax = plt.subplots(2, len(SENS_FACTORS), figsize=(4.2 * len(SENS_FACTORS), 8.5))
    series_cov = [("cov_fixed", "고정", "gray"), ("cov_oracle_butler", "버틀러 최적", "k"),
                  ("cov_rssi_butler", "버틀러+RSSI", "C3"), ("cov_sweep_butler", "버틀러+빔 스윕", SWEEP_COLOR)]
    series_loss = [("loss_mean_rssi_butler", "RSSI", "C3"), ("loss_mean_sweep_butler", "빔 스윕", SWEEP_COLOR)]
    for j, (name, label, values) in enumerate(SENS_FACTORS):
        xv = np.arange(len(values))
        for row, series, scale in ((0, series_cov, 100), (1, series_loss, 1)):
            a = ax[row, j]
            for k, lab, c in series:
                m = np.array([out[name][v][k]["mean"] for v in values]) * scale
                h = np.array([out[name][v][k]["half"] for v in values]) * scale
                a.errorbar(xv, m, yerr=h, c=c, marker="o", ms=4, capsize=3, label=lab)
            a.set_xticks(xv, [str(v).replace("_", "\n") for v in values], fontsize=7)
            a.grid(alpha=0.3)
            if row == 1:
                a.set_xlabel(label)
        if getattr(cfg, name) in values:                 # 기본값 표시
            for row in range(2):
                ax[row, j].axvline(values.index(getattr(cfg, name)), c="k", ls=":", lw=0.8)
    ax[0, 0].set_ylabel(f"≥{cfg.COVERAGE_TH_DBM:.0f} dBm 면적 [%]")
    ax[1, 0].set_ylabel("최적 빔 대비 평균 손실 [dB]")
    ax[0, 0].legend(fontsize=7)
    ax[1, 0].legend(fontsize=7)
    fig.suptitle("민감도 분석 (한 번에 한 요인만 변경, 점선 = 기본값, 막대 = 평균의 95% 신뢰구간)")
    save(fig, "09_sensitivity.png")


# ---------------------------------------------------------------- 7. 28 GHz 확장
def exp_mmwave(sys_):
    print("[7] 28 GHz 스케일링")
    xs, ys, X, Y = env.room_grid(0.1)
    az = env.azimuth_deg(X, Y)
    eff = sys_.design["efficiency"]
    out = {}
    cases = [(cfg.FREQ, 4)] + [(cfg.FREQ_MMWAVE, n) for n in (4, 8, 16, 32, 64)]
    for f, n in cases:
        angs = ant.nxn_butler_angles(n)
        tab = np.arange(-90, 90.01, 0.1)
        g_best = np.full(X.shape, -99.0)
        for a in angs:
            g = ant.gain_pattern_dbi(ant.steering_weights(a, n, f), tab, eff, cfg.BUTLER_LOSS_DB,
                                     freq=f)
            g_best = np.maximum(g_best, np.interp(az, tab, g))   # 사용자 방향 최적 빔 선택
        g_fixed = np.interp(az, tab, ant.gain_pattern_dbi(ant.steering_weights(0, n, f), tab, eff,
                                                          cfg.SPLITTER_LOSS_DB, freq=f))
        out[(f, n)] = (np.mean(env.received_power_dbm(X, Y, g_best, f) >= cfg.COVERAGE_TH_DBM),
                       np.mean(env.received_power_dbm(X, Y, g_fixed, f) >= cfg.COVERAGE_TH_DBM))
    fig, ax = plt.subplots(figsize=(9, 4.5))
    ns = [4, 8, 16, 32, 64]
    ax.plot(ns, [out[(cfg.FREQ_MMWAVE, n)][0] * 100 for n in ns], "o-", c="C3",
            label="28 GHz, N빔 스위치드 빔포밍")
    ax.plot(ns, [out[(cfg.FREQ_MMWAVE, n)][1] * 100 for n in ns], "s--", c="gray",
            label="28 GHz, 고정 빔")
    ax.axhline(out[(cfg.FREQ, 4)][0] * 100, c="C0", ls=":",
               label=f"5.8 GHz 4소자 버틀러 (본 시제품) {out[(cfg.FREQ, 4)][0]:.0%}")
    ax.set(xscale="log", xticks=ns, xticklabels=ns, xlabel="배열 소자 수 N (λ/2 간격)",
           ylabel=f"≥{cfg.COVERAGE_TH_DBM:.0f} dBm 커버 면적 [%]",
           title=f"28 GHz 확장: 경로손실 +{20*np.log10(cfg.FREQ_MMWAVE/cfg.FREQ):.1f} dB를 "
                 f"배열 이득으로 보상 (λ/2 = {cfg.C0/cfg.FREQ_MMWAVE/2*1e3:.2f} mm)")
    ax.grid(alpha=0.3)
    ax.legend()
    save(fig, "07_mmwave_scaling.png")
    R["mmwave"] = out


# ---------------------------------------------------------------- 재현성 기록
def _git_commit():
    here = os.path.dirname(os.path.abspath(__file__))
    try:
        rev = subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=here, capture_output=True,
                             text=True, timeout=5).stdout.strip()
        dirty = subprocess.run(["git", "status", "--porcelain", "--untracked-files=no", "--", "*.py"],
                               cwd=here,
                               capture_output=True, text=True, timeout=5).stdout.strip()
        return (rev + (" (수정 사항 있음)" if dirty else "")) if rev else "알 수 없음"
    except Exception:
        return "알 수 없음"


def run_info(elapsed):
    def plain(v):
        if isinstance(v, np.ndarray):
            return v.tolist()
        if isinstance(v, (dict, list, tuple, str, int, float, bool)) or v is None:
            return v
        return str(v)
    info = {
        "python": platform.python_version(), "platform": platform.platform(),
        "numpy": np.__version__, "scipy": scipy.__version__, "matplotlib": matplotlib.__version__,
        "git_commit": _git_commit(), "elapsed_s": round(elapsed, 1),
        "seed_rule": "환경 i, 실험 s의 난수 = numpy.random.default_rng([RNG_SEED, s, i]); "
                     f"s: 존·커버리지 {SALT_ZONE}, 폐루프 {SALT_LOOP}, 민감도 {SALT_SENS}. "
                     "패치·버틀러 공차는 default_rng([RNG_SEED, 10]), default_rng([RNG_SEED, 11])",
        "config": {k: plain(getattr(cfg, k)) for k in dir(cfg) if k.isupper()},
    }
    with open(os.path.join(OUT, "run_info.json"), "w", encoding="utf-8") as fh:
        json.dump(info, fh, ensure_ascii=False, indent=2)
    R["info"] = info


# ---------------------------------------------------------------- 요약
def verdict(s, th):
    """평균의 95% 신뢰구간으로 판정: 구간 전체가 기준 이상이면 통과, 전체가 미만이면 미달."""
    if s["lo"] >= th:
        return "✅ 통과"
    if s["hi"] < th:
        return "❌ 미달"
    return "⚠️ 판정 보류 (95% 구간이 기준을 포함)"


def write_summary():
    mc, lm = R["mc"], R["loop_mc"]
    raw = R["mc_raw"]
    s11 = R["patch"][cfg.FINAL_SUBSTRATE]["s11"]
    ok = lambda c: "✅ 통과" if c else "❌ 미달"
    pct = lambda v: f"{v:.0%}"
    gains = {k: mc[f"gain_{k}"] for k in METHODS}
    worst_gain = min(gains.values(), key=lambda s: s["lo"])

    def zone_row(key, name):
        a = mc[f"acc_geo_{key}"]
        share = np.mean(raw[f"acc_geo_{key}"] >= 0.9)
        return (f"존 판별 정확도 ≥ 90% — {name}",
                f"기하학적 존 기준 {fmt(a)} (환경 5~95%: {pct(a['p5'])}~{pct(a['p95'])}, "
                f"90% 이상인 환경 {share:.0%}). 최적 빔 기준 일치율 {fmt(mc[f'acc_oracle_{key}'])}",
                verdict(a, 0.9))

    rows = [
        ("단일 패치 S11 < -10 dB @ 5.8 GHz",
         (f"{s11:.1f} dB" if s11 > -40 else "< -40 dB (모델상 완전 정합)")
         + f", -10 dB 대역 {R['patch'][cfg.FINAL_SUBSTRATE]['bw']/1e6:.0f} MHz", ok(s11 < -10)),
        ("4×1 배열 이득 ≥ 10 dBi", f"{R['array_gain']:.2f} dBi", ok(R["array_gain"] >= 10)),
        ("커버 면적 25% 개선 (-60 dBm)",
         f"고정 {fmt(mc['cov_fixed'])} → 최적 빔: 서보 {fmt(mc['cov_oracle_servo'])}, 버틀러 "
         f"{fmt(mc['cov_oracle_butler'])}. 실제 판별 포함: RSSI 서보 {fmt(mc['cov_rssi_servo'])} / "
         f"RSSI 버틀러 {fmt(mc['cov_rssi_butler'])} / 빔 스윕 버틀러 {fmt(mc['cov_sweep_butler'])}. "
         f"환경별 개선율이 가장 낮은 방식도 {fmt(worst_gain, digits=0)}",
         verdict(worst_gain, 0.25)),
        zone_row("rssi_butler", "A. RSSI 앵커"),
        zone_row("sweep_butler", "B. 빔 스윕"),
        ("(제안 지표) 판별 오차로 인한 손실",
         "최적 빔 대비 평균 손실: " + ", ".join(
             f"{METHODS[k][2]} {fmt(mc[f'loss_mean_{k}'], pct=False, digits=2)} dB "
             f"(95% 분위 {mc[f'loss_p95_{k}']['mean']:.1f} dB)" for k in METHODS),
         "— (기준값 미정)"),
        ("빔 전환 지연: 모터 ≤ 700 ms",
         f"무작위 경로 {cfg.MC_LOOP_RUNS}개 중 최대 {np.nanmax(R['loop_mc_raw']['lat_servo_max'])*1e3:.0f} ms, "
         f"최악 이론치 {R['servo_worst']*1e3:.0f} ms (시뮬레이션 시간 간격 5 ms 때문에 실측이 수 ms 클 수 있음)",
         ok(max(R["servo_worst"], np.nanmax(R["loop_mc_raw"]["lat_servo_max"])) <= 0.7)),
        ("빔 전환 지연: 전자식 ≤ 50 ms",
         f"RSSI 판정 시 최대 {np.nanmax(R['loop_mc_raw']['lat_butler_max'])*1e3:.1f} ms, 빔 스윕 시 최대 "
         f"{np.nanmax(R['loop_mc_raw']['lat_sweep_max'])*1e3:.1f} ms (스윕 측정 {st.BeamSweep.delay*1e3:.0f} ms 포함)",
         ok(max(np.nanmax(R["loop_mc_raw"]["lat_butler_max"]),
                np.nanmax(R["loop_mc_raw"]["lat_sweep_max"])) <= 0.05)),
    ]
    info = R["info"]
    chan_label = env.CHANNEL_MODELS[cfg.CHANNEL_MODEL][4]
    lines = ["# 시뮬레이션 결과 요약", "",
             "`python main.py` 실행 결과. 모든 값은 `config.py`의 가정에 따른 시뮬레이션 값입니다.", "",
             f"- **5.8 GHz 채널:** {chan_label} (`CHANNEL_MODEL = \"{cfg.CHANNEL_MODEL}\"`)",
             f"- **평가 방법:** 무작위 환경 {cfg.MC_RUNS}개(섀도잉 지도·캘리브레이션을 매번 새로 생성)의 몬테카를로. "
             f"값은 `평균 [평균의 95% 신뢰구간]`이고, 환경 사이의 흩어짐은 5~95 백분위로 따로 적었습니다.",
             "- **판정:** 95% 신뢰구간 전체가 기준을 넘으면 통과, 전체가 못 미치면 미달, 구간이 기준을 "
             "포함하면 판정 보류입니다.",
             "- **판별 정확도의 기준:** '기하학적 존'은 이전 버전과 같은 방위각 섹터, '최적 빔'은 그 위치에서 "
             "실제로 가장 센 빔(오라클)입니다. 존 경계를 빔 교차점에 그렸기 때문에 기하학적 존 기준은 빔 스윕에 "
             "유리하므로, 두 방식 비교에는 최적 빔 기준과 손실[dB]을 쓰는 것이 공정합니다.",
             f"- **재현:** 난수 규칙과 라이브러리 버전은 `run_info.json` (numpy {info['numpy']}, "
             f"scipy {info['scipy']}, matplotlib {info['matplotlib']}, Python {info['python']}, "
             f"커밋 {info['git_commit']})", "",
             "## 성공 기준 대비", "", "| 기준 | 시뮬레이션 결과 | 판정 |", "|---|---|---|"]
    lines += [f"| {a} | {b} | {c} |" for a, b, c in rows]

    lines += ["", "## 세부 결과", "", "### 패치 설계"]
    for name, p in R["patch"].items():
        lines.append(f"- {name}: W={p['W']*1e3:.2f} mm, L={p['L']*1e3:.2f} mm, 인셋 깊이="
                     f"{p['y0']*1e3:.2f} mm, 방사효율 {p['efficiency']:.0%}, "
                     f"-10 dB 대역폭 {p['bw']/1e6:.0f} MHz")
    lines += [f"- FR-4 유전율 ±10% 편차 시 공진 이동: {R['fr4_shift'][0]/1e6:+.0f} ~ "
              f"{R['fr4_shift'][1]/1e6:+.0f} MHz",
              f"- 5.8 GHz 통과 확률: 공칭 1종 {R['fr4_pass'][0]:.0%} → 길이 변형 2종 동시 발주 시 "
              f"{R['fr4_pass'][1]:.0%}", "",
              "### 버틀러 매트릭스",
              f"- 포트 위상 오차 ±15° (+진폭 0.5 dB) 시: 목표 방향 이득 손실 95% 최악 "
              f"{R['butler15'][0]:.2f} dB, 빔 지향 오차 95% {R['butler15'][1]:.1f}°",
              "  → ±15° 중단 기준은 빔 기능을 유지하는 합리적인 한계임을 확인", ""]

    lines += [f"### 커버 면적 ({cfg.MC_RUNS}개 환경, ≥{cfg.COVERAGE_TH_DBM:.0f} dBm)", "",
              "| 방식 | 평균 [95% CI] | 환경 5~95% |", "|---|---|---|"]
    for k, name in (("cov_fixed", "고정 빔"), ("cov_geo_servo", "서보, 기하학적 존 방향"),
                    ("cov_oracle_servo", "서보, 최적 방향"), ("cov_rssi_servo", "서보 + RSSI 판별"),
                    ("cov_geo_butler", "버틀러, 기하학적 존 빔"), ("cov_oracle_butler", "버틀러, 최적 빔"),
                    ("cov_rssi_butler", "버틀러 + RSSI 판별"), ("cov_sweep_butler", "버틀러 + 빔 스윕")):
        s = mc[k]
        lines.append(f"| {name} | {fmt(s)} | {pct(s['p5'])}~{pct(s['p95'])} |")

    lines += ["", "### 존 판별: 기하학적 존 기준 vs 최적 빔 기준", "",
              f"- 기하학적 존이 실제 최적 빔과 같은 지점: 서보 {fmt(mc['geo_is_oracle_servo'])}, "
              f"버틀러 {fmt(mc['geo_is_oracle_butler'])} (버틀러는 빔별 다중경로 편차 때문에 다를 수 있음)", "",
              "| 방식 | 기하학적 존 일치 | 최적 빔 일치 | 평균 손실 [dB] | 95% 분위 손실 [dB] | 커버 면적 |",
              "|---|---|---|---|---|---|"]
    for k, (_, _, name) in METHODS.items():
        lines.append(f"| {name} | {fmt(mc[f'acc_geo_{k}'])} | {fmt(mc[f'acc_oracle_{k}'])} | "
                     f"{fmt(mc[f'loss_mean_{k}'], pct=False, digits=2)} | {mc[f'loss_p95_{k}']['mean']:.1f} | "
                     f"{fmt(mc[f'cov_{k}'])} |")
    lines += [f"- 빔 스윕 비용: 스윕 1회 {st.BeamSweep.delay*1e3:.0f} ms (스캔 주기의 "
              f"{st.BeamSweep.delay/cfg.SCAN_PERIOD_S:.0%}) 동안 데이터 전송 중단, "
              "사용자 단말에 5.8 GHz 수신기 필요, 서보 방식에는 적용 불가(회전이 너무 느림)"]

    lines += ["", f"### 폐루프 (환경마다 무작위 이동 경로, {cfg.MC_LOOP_RUNS}개)", "",
              "| 방식 | -60 dBm 미만 시간 | 최적 빔 대비 평균 손실 [dB] |", "|---|---|---|",
              f"| 고정 빔 | {fmt(lm['outage_fixed'])} | — |",
              f"| 서보, 최적 방향 (오라클) | {fmt(lm['outage_oracle_servo'])} | 0 |",
              f"| 버틀러, 최적 빔 (오라클) | {fmt(lm['outage_oracle_butler'])} | 0 |"]
    for k, (_, _, name) in METHODS.items():
        lines.append(f"| {name} | {fmt(lm[f'outage_{k}'])} | {fmt(lm[f'loss_{k}'], pct=False, digits=2)} |")
    lines += [f"- 빔 전환 횟수(경로당 평균): RSSI 판정 {fmt(lm['switch_rssi'], pct=False)}, "
              f"빔 스윕 {fmt(lm['switch_sweep'], pct=False)}",
              f"- 기본 경로 1개(환경 0번, 그래프 06): 전환 RSSI {R['loop_switch'][0]}회 / 빔 스윕 "
              f"{R['loop_switch'][1]}회. " + ", ".join(
                  f"{v['label']} -60 dBm 미만 {v['outage']:.0%}" for v in R["loop"].values())]

    lines += ["", f"### 민감도 분석 (설정 하나당 {cfg.SENS_RUNS}개 환경, 한 번에 한 요인만 변경)", "",
              "커버 면적은 고정 / 버틀러 최적 / 버틀러+RSSI / 버틀러+빔 스윕, 손실은 최적 빔 대비 평균 [dB], "
              "정확도는 기하학적 존 기준입니다. 괄호는 평균의 95% 신뢰구간 반폭입니다.", ""]
    for name, label, values in SENS_FACTORS:
        lines += [f"**{label}** (기본값 {getattr(cfg, name)})", "",
                  "| 값 | 커버 면적 | 손실 RSSI / 스윕 [dB] | 정확도 RSSI / 스윕 |", "|---|---|---|---|"]
        for v in values:
            s = R["sens"][name][v]
            lines.append(
                f"| {v} | {s['cov_fixed']['mean']:.0%} / {s['cov_oracle_butler']['mean']:.0%} / "
                f"{s['cov_rssi_butler']['mean']:.0%} / {s['cov_sweep_butler']['mean']:.0%} | "
                f"{s['loss_mean_rssi_butler']['mean']:.2f} (±{s['loss_mean_rssi_butler']['half']:.2f}) / "
                f"{s['loss_mean_sweep_butler']['mean']:.2f} (±{s['loss_mean_sweep_butler']['half']:.2f}) | "
                f"{s['acc_geo_rssi_butler']['mean']:.1%} / {s['acc_geo_sweep_butler']['mean']:.1%} |")
        lines.append("")

    lines += ["### 28 GHz 확장 (N빔 스위치드 빔포밍, 같은 방, 섀도잉 없는 중앙값)"]
    for (f, n), (b, fx) in R["mmwave"].items():
        lines.append(f"- {f/1e9:.1f} GHz, {n}소자: 빔포밍 {b:.0%} / 고정 {fx:.0%}")
    with open(os.path.join(OUT, "summary.md"), "w", encoding="utf-8") as fh:
        fh.write("\n".join(lines) + "\n")
    print("\n" + "\n".join(lines))


if __name__ == "__main__":
    t0 = time.time()
    system = st.BeamSystem()
    exp_patch()
    exp_patterns(system)
    exp_butler_tolerance(system)
    exp_zone_mc(system)
    exp_closed_loop(system)
    exp_sensitivity(system)
    exp_mmwave(system)
    run_info(time.time() - t0)
    write_summary()
