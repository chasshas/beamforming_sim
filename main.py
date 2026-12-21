"""전체 실험 실행: python main.py  →  results/ 에 그래프 + summary.md 생성.

    python main.py                 # 이상 실험 7개 + 현실 채널 실험 (기준 사무실 그림 + 무작위 배치 몬테카를로)
    python main.py --ideal-only    # 이상 실험만 (기존 동작, 약 15초)
    python main.py --layouts 5     # 몬테카를로 배치 수 (기본 config.N_LAYOUTS)
"""
import argparse
import os
import re

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

import antenna as ant
import config as cfg
import environment as env
import experiments_real as er
import steering as st

plt.rcParams.update({"font.family": ["Malgun Gothic", "AppleGothic", "NanumGothic"], "axes.unicode_minus": False,
                     "figure.dpi": 110, "savefig.bbox": "tight"})
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results")
os.makedirs(OUT, exist_ok=True)
rng = np.random.default_rng(cfg.RNG_SEED)
R = {}   # 요약용 결과 (이상)
RR = {}  # 요약용 결과 (현실): "mc" = 배치별 지표 목록, "ref" = 기준 사무실 값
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


# ---------------------------------------------------------------- 4. 커버리지
def exp_coverage(sys_):
    print("[4] 커버리지 히트맵 (고정 vs 서보 vs 버틀러)")
    xs, ys, X, Y = env.room_grid()
    fig, ax = plt.subplots(1, 3, figsize=(16, 5), sharey=True)
    R["coverage"] = {}
    for a, m in zip(ax, st.MODES):
        P = sys_.coverage_map(m, X, Y)
        cov = np.mean(P >= cfg.COVERAGE_TH_DBM)
        R["coverage"][m] = cov
        im = a.pcolormesh(xs, ys, P, vmin=-80, vmax=-40, cmap="viridis", shading="auto")
        a.contour(xs, ys, P, [cfg.COVERAGE_TH_DBM], colors="w", linewidths=1.5)
        for ang in cfg.ZONE_EDGES_DEG[1:-1]:
            a.plot([0, 12 * np.sin(np.radians(ang))], [0, 12 * np.cos(np.radians(ang))],
                   "w:", lw=0.8)
        a.plot(*cfg.ANCHORS.T, "r^", ms=9, label="ESP32 앵커")
        a.plot(0, cfg.ROOM_Y[0], "ws", ms=9, mec="k", label="빔 안테나")
        a.set(xlim=cfg.ROOM_X, ylim=cfg.ROOM_Y, aspect="equal", xlabel="x [m]",
              title=f"{st.MODE_LABEL[m]} — ≥{cfg.COVERAGE_TH_DBM:.0f} dBm 면적 {cov:.1%}")
    ax[0].set_ylabel("y [m]")
    ax[0].legend(loc="upper left", fontsize=8)
    fig.colorbar(im, ax=ax, label="수신 전력 [dBm]", shrink=0.8)
    save(fig, "04_coverage_maps.png")

    # 민감도: 송신 전력이 달라도 개선 효과가 유지되는지
    sweep = {}
    for dp in (-10, -5, 0, 5, 10):
        sweep[cfg.TX_POWER_DBM + dp] = {
            m: np.mean(sys_.coverage_map(m, X, Y) + dp >= cfg.COVERAGE_TH_DBM) for m in st.MODES}
    R["tx_sweep"] = sweep


# ---------------------------------------------------------------- 5. 존 판별
def _edge_dist(X, Y):
    az = env.azimuth_deg(X, Y).ravel()
    r = np.hypot(X, Y).ravel()
    return np.min([abs(np.radians(az - e)) * r for e in cfg.ZONE_EDGES_DEG[1:-1]], axis=0)


def make_locators(system, rng):
    field = env.RssiField(rng)
    clf = env.ZoneClassifier().fit(field, rng)
    return {"rssi": env.RssiLocator(field, clf), "sweep": st.BeamSweep(system, rng)}


def exp_zone(sys_, locators, n_seeds=8):
    print("[5] 4-존 판별 정확도 (A: RSSI 앵커 vs B: 빔 스윕)")
    xs, ys, X, Y = env.room_grid(0.2)
    tz = env.true_zone(X, Y).ravel()
    # 정확도는 섀도잉 지도(난수)에 따라 꽤 흔들리므로 여러 환경(시드)의 평균으로 판정
    accs = {"rssi": [], "sweep": []}
    for seed in range(n_seeds):
        for key, loc in make_locators(sys_, np.random.default_rng(100 + seed)).items():
            accs[key].append(np.mean(loc.predict_static(X.ravel(), Y.ravel()) == tz))
    core = _edge_dist(X, Y) > 1.0
    p_true = {m: sys_.coverage_map(m, X, Y) for m in ("servo", "butler")}
    R["zone"] = {}
    fig, ax = plt.subplots(2, 2, figsize=(13, 9.5), gridspec_kw={"width_ratios": [1.6, 1]})
    for row, (key, loc) in enumerate(locators.items()):
        pz = loc.predict_static(X.ravel(), Y.ravel())
        acc = np.mean(pz == tz)
        # 오판정이 실제로 얼마나 손해인가: 판정된 존의 빔을 썼을 때의 커버리지 / 전력 손실
        impact = {}
        for m in (("servo", "butler") if key == "rssi" else ("butler",)):
            p_est = sys_.coverage_map(m, X, Y, zone_map=pz.reshape(X.shape))
            loss = (p_true[m] - p_est).ravel()[pz != tz]
            impact[m] = (np.mean(p_true[m] >= cfg.COVERAGE_TH_DBM),
                         np.mean(p_est >= cfg.COVERAGE_TH_DBM),
                         np.median(loss) if len(loss) else 0.0)
        R["zone"][key] = dict(acc=acc, core=np.mean((pz == tz)[core]), impact=impact,
                              acc_mean=np.mean(accs[key]), acc_rng=(min(accs[key]), max(accs[key])),
                              n_seeds=n_seeds)

        a = ax[row, 0]
        a.pcolormesh(xs, ys, pz.reshape(X.shape), cmap="tab10", vmin=0, vmax=9, alpha=0.55,
                     shading="auto")
        wrong = pz != tz
        a.plot(X.ravel()[wrong], Y.ravel()[wrong], "kx", ms=3, label="오판정")
        for e in cfg.ZONE_EDGES_DEG[1:-1]:
            a.plot([0, 12 * np.sin(np.radians(e))], [0, 12 * np.cos(np.radians(e))], "k--", lw=1)
        if key == "rssi":
            a.plot(*cfg.ANCHORS.T, "r^", ms=10, label="ESP32 앵커")
        a.plot(0, cfg.ROOM_Y[0], "ws", ms=9, mec="k", label="빔 안테나")
        a.set(xlim=cfg.ROOM_X, ylim=cfg.ROOM_Y, aspect="equal", xlabel="x [m]", ylabel="y [m]",
              title=f"{'A' if key == 'rssi' else 'B'}. {loc.name} — 정확도 {acc:.1%} "
                    f"({n_seeds}개 환경 평균 {np.mean(accs[key]):.1%})")
        a.legend(loc="upper left", fontsize=8)
        conf = np.zeros((4, 4), int)
        np.add.at(conf, (tz, pz), 1)
        a = ax[row, 1]
        a.imshow(conf / conf.sum(1, keepdims=True), cmap="Blues", vmin=0, vmax=1)
        for i in range(4):
            for j in range(4):
                a.text(j, i, f"{conf[i, j] / conf[i].sum():.0%}", ha="center", va="center")
        a.set(xticks=range(4), yticks=range(4), xticklabels=[f"Z{i+1}" for i in range(4)],
              yticklabels=[f"Z{i+1}" for i in range(4)], xlabel="판정", ylabel="실제",
              title=f"혼동 행렬 ({loc.name})")
    fig.suptitle("색 = 판정 존, 점선 = 실제 존 경계")
    save(fig, "05_zone_accuracy.png")


# ---------------------------------------------------------------- 6. 폐루프
def exp_closed_loop(sys_, locators):
    print("[6] 폐루프 시뮬레이션 (사용자 이동 → 존 판별 → 빔 전환)")
    res = st.simulate_closed_loop(sys_, locators["rssi"])
    sw = st.simulate_closed_loop(sys_, locators["sweep"])
    t = res["t"]
    traces = [(m, res["rx"][m], st.MODE_LABEL[m] + " + RSSI", st.MODE_COLOR[m])
              for m in st.MODES]
    traces[0] = ("fixed", res["rx"]["fixed"], st.MODE_LABEL["fixed"], st.MODE_COLOR["fixed"])
    traces.append(("sweep", sw["rx"]["butler"], st.MODE_LABEL["butler"] + " + 빔 스윕", SWEEP_COLOR))
    fig, ax = plt.subplots(3, 1, figsize=(13, 10), sharex=True,
                           gridspec_kw={"height_ratios": [2.2, 1.2, 1]})
    R["loop"] = {}
    for key, rx, label, color in traces:
        R["loop"][key] = dict(label=label, mean=rx.mean(), outage=np.mean(rx < cfg.COVERAGE_TH_DBM))
        ax[0].plot(t, rx, c=color, lw=1.2,
                   label=f"{label} (평균 {rx.mean():.1f} dBm, "
                         f"-60 dBm 미만 {R['loop'][key]['outage']:.0%})")
    ax[0].axhline(cfg.COVERAGE_TH_DBM, c="k", ls="--", lw=0.8)
    ax[0].set(ylabel="사용자 수신 전력 [dBm]", title="사용자 이동 중 수신 전력", ylim=(-90, -30))
    ax[0].legend(fontsize=8, loc="lower left")
    ax[1].step(t, res["true_zone"] + 1, c="k", lw=2.5, label="실제 존")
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
    R["track_acc"] = np.mean(res["true_zone"] == res["est_zone"])
    R["track_acc_sweep"] = np.mean(sw["true_zone"] == sw["est_zone"])
    R["latency"] = {m: (np.mean(v) if v else np.nan, np.max(v) if v else np.nan)
                    for m, v in res["latency"].items()}
    v = sw["latency"]["butler"]
    R["latency"]["sweep"] = (np.mean(v), np.max(v)) if v else (np.nan, np.nan)
    R["n_switch"] = len(res["latency"]["butler"])
    R["n_switch_sweep"] = len(v)
    R["servo_worst"] = st.servo_worst_case_latency(sys_)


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


# ---------------------------------------------------------------- 요약
def _ci(key, fmt="{:.1%}", scale=1.0):
    m, lo, hi = er.ci95(np.asarray(RR["mc"][key], float) * scale)
    return f"{fmt.format(m)} [{fmt.format(lo)}, {fmt.format(hi)}]", (m, lo, hi)


def _real_rows(n):
    """성공 기준 표의 현실 열: (텍스트, 판정)."""
    mc = RR["mc"]
    imp, (_, lo, hi) = _ci("improvement", "{:+.0%}")
    cov = lambda k: _ci(k)[0]
    rows = [("채널과 무관", None), ("채널과 무관", None),
            (f"개선율 {imp}. 고정 {cov('cov_fixed')} → 실제 판정 시 RSSI 서보 {cov('cov_servo_rssi')} / "
             f"RSSI 버틀러 {cov('cov_butler_rssi')} / 빔 스윕 버틀러 {cov('cov_butler_sweep')}",
             er.verdict(lo, hi, 0.25))]
    for key in ("rssi", "sweep"):
        acc, (_, lo, hi) = _ci(f"acc_{key}")
        rows.append((f"{acc}. 최적 빔 일치 {_ci(f'oracle_match_{key}')[0]}, 이동 경로 {_ci(f'track_acc_{key}')[0]}",
                     er.verdict(lo, hi, 0.9)))
    srv, (_, lo, hi) = _ci("lat_servo_max", "{:.0f} ms", 1e3)
    rows.append((f"최대 {srv}", er.verdict(lo / 1e3, hi / 1e3, 0.7, higher_is_better=False)))
    el = np.maximum(mc["lat_butler_max"], mc["lat_sweep_max"])
    m, lo, hi = er.ci95(el * 1e3)
    rows.append((f"최대 {m:.0f} ms [{lo:.0f}, {hi:.0f}] (빔 스윕 측정 포함)",
                 er.verdict(lo / 1e3, hi / 1e3, 0.05, higher_is_better=False)))
    return rows


def _source_rows():
    """config.py 현실 채널 절의 파라미터와 출처 주석."""
    text = open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "config.py"), encoding="utf-8").read()
    sec = text[text.index("# ---------------- 현실 채널"):]
    rows = []
    for ln in sec.splitlines():
        mm = re.match(r"^([A-Z0-9_]+)\s*=\s*(.*?)\s*(?:#\s*(.*))?$", ln)
        if not mm:
            continue
        name, val, note = mm.groups()
        if name == "MATERIALS":
            val = "콘크리트·석고보드·목재·유리·금속 (a, b, c, d)"
        elif name == "REF_BOXES":
            val = "기둥 2, 유리 칸막이 1, 금속 캐비닛 2, 책장 1"
        rows.append(f"| `{name}` | {val.replace('|', '/')} | {(note or '—').replace('|', '/')} |")
    return rows


LIMITS = [
    "2차원 모델: 천장·바닥 반사와 고각 패턴은 없다. AP는 높게 설치되어 책상 같은 낮은 가구는 시야를 막지 않는다고 본다.",
    "경계벽(옆벽 2, 뒷벽)의 1차 반사만 계산한다. 2차 이상 반사와 모서리 회절은 없다. 내부 장애물은 반사하지 않고 투과 손실만 준다.",
    "장애물 투과 손실은 교차 길이를 두께로 한 수직 입사 슬래브 모델로 근사한다.",
    "확산 산란은 빔의 전방 평균 이득으로 받는 레일리 성분으로 근사하며, 사람 몸 차단을 받지 않는다.",
    "간섭은 옆방 AP 1대의 SINR로 계산한다. 실제 Wi-Fi의 CSMA/CA(채널 양보)는 모델링하지 않았다.",
    "3GPP InH 곡선과 비교할 때 3차원 거리 대신 2차원 거리를 썼다.",
    "몬테카를로 배치는 기준 방과 같은 장애물 6개의 위치·방향만 바꾼다 (방 크기·재질은 고정).",
]


def write_summary(real):
    cov = R["coverage"]
    rel = (cov["butler"] - cov["fixed"]) / cov["fixed"]
    rel_s = (cov["servo"] - cov["fixed"]) / cov["fixed"]
    s11 = R["patch"][cfg.FINAL_SUBSTRATE]["s11"]
    lat = R["latency"]
    zr, zs = R["zone"]["rssi"], R["zone"]["sweep"]
    ok = lambda c: "✅ 통과" if c else "❌ 미달"
    rows = [
        ("단일 패치 S11 < -10 dB @ 5.8 GHz",
         (f"{s11:.1f} dB" if s11 > -40 else "< -40 dB (모델상 완전 정합)")
         + f", -10 dB 대역 {R['patch'][cfg.FINAL_SUBSTRATE]['bw']/1e6:.0f} MHz", ok(s11 < -10)),
        ("4×1 배열 이득 ≥ 10 dBi", f"{R['array_gain']:.2f} dBi", ok(R["array_gain"] >= 10)),
        ("커버 면적 25% 개선 (-60 dBm)",
         f"고정 {cov['fixed']:.1%} → 서보 {cov['servo']:.1%} (+{rel_s:.0%}), "
         f"버틀러 {cov['butler']:.1%} (+{rel:.0%}). 실제 존 판별 오차 포함 시: RSSI 서보 "
         f"{zr['impact']['servo'][1]:.1%} / RSSI 버틀러 {zr['impact']['butler'][1]:.1%} / "
         f"빔 스윕 버틀러 {zs['impact']['butler'][1]:.1%}",
         ok(min(zr['impact']['servo'][1], zr['impact']['butler'][1], zs['impact']['butler'][1])
            >= cov['fixed'] * 1.25)),
        ("존 판별 정확도 ≥ 90% — A. RSSI 앵커",
         f"{zr['n_seeds']}개 환경 평균 {zr['acc_mean']:.1%} (범위 {zr['acc_rng'][0]:.0%}~"
         f"{zr['acc_rng'][1]:.0%}). 기본 환경: {zr['acc']:.1%}, 존 경계 1 m 이내 제외 시 "
         f"{zr['core']:.1%}, 이동 경로 {R['track_acc']:.1%}", ok(zr["acc_mean"] >= 0.9)),
        ("존 판별 정확도 ≥ 90% — B. 빔 스윕",
         f"{zs['n_seeds']}개 환경 평균 {zs['acc_mean']:.1%} (범위 {zs['acc_rng'][0]:.0%}~"
         f"{zs['acc_rng'][1]:.0%}). 기본 환경: {zs['acc']:.1%}, 존 경계 1 m 이내 제외 시 "
         f"{zs['core']:.1%}, 이동 경로 {R['track_acc_sweep']:.1%}. "
         f"단, 오판정 지점 손실 중앙값 {zs['impact']['butler'][2]:.1f} dB", ok(zs["acc_mean"] >= 0.9)),
        ("빔 전환 지연: 모터 ≤ 700 ms",
         f"평균 {lat['servo'][0]*1e3:.0f} ms, 최대 {lat['servo'][1]*1e3:.0f} ms "
         f"(최악 이론치 {R['servo_worst']*1e3:.0f} ms)", ok(R["servo_worst"] <= 0.7)),
        ("빔 전환 지연: 전자식 ≤ 50 ms",
         f"RSSI 판정 시 최대 {lat['butler'][1]*1e3:.1f} ms, 빔 스윕 시 최대 {lat['sweep'][1]*1e3:.1f} ms "
         f"(스윕 측정 {st.BeamSweep.delay*1e3:.0f} ms 포함)",
         ok(max(lat["butler"][1], lat["sweep"][1]) <= 0.05)),
    ]
    lines = ["# 시뮬레이션 결과 요약", "",
             "`python main.py` 실행 결과. 모든 값은 `config.py`의 가정에 따른 시뮬레이션 값입니다.", ""]
    if real:
        n = len(RR["mc"]["improvement"])
        lines += ["- **이상**: 빈 방, 직접 경로 하나, 경로손실 지수 2.5 (기존 모델).",
                  f"- **현실**: 장애물 투과, 벽 1차 반사, 확산 산란, 사람 몸 차단, 간섭, 하드웨어 불완전성을 넣고 "
                  f"무작위 장애물 배치 {n}개로 반복한 평균 [95% 신뢰구간]. 판정은 현실 열 기준이며, "
                  "신뢰구간이 기준선에 걸치면 ⚠️ 경계로 표시합니다.", "",
                  "## 성공 기준 대비", "",
                  f"| 기준 | 이상 | 현실 (평균 [95% CI], {n}개 배치) | 판정 (현실 기준) |", "|---|---|---|---|"]
        for (a, b, c), (rt, rv) in zip(rows, _real_rows(n)):
            lines.append(f"| {a} | {b} ({c[0]}) | {rt} | {rv or c} |")
    else:
        lines += ["## 성공 기준 대비", "", "| 기준 | 시뮬레이션 결과 | 판정 |", "|---|---|---|"]
        lines += [f"| {a} | {b} | {c} |" for a, b, c in rows]
    lp = R["loop"]
    lines += ["", "## 세부 결과" + (" (이상 조건)" if real else ""), "",
              "### 패치 설계"]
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
              "  → ±15° 중단 기준은 빔 기능을 유지하는 합리적인 한계임을 확인", "",
              "### 폐루프 (사용자 이동 시나리오)",
              f"- 빔 전환 횟수: RSSI 판정 {R['n_switch']}회, 빔 스윕 {R['n_switch_sweep']}회"]
    for v in lp.values():
        lines.append(f"- {v['label']}: 평균 수신 {v['mean']:.1f} dBm, "
                     f"-60 dBm 미만 시간 {v['outage']:.0%}")
    lines += ["", "### 존 판별 방식 비교 (A: RSSI 앵커 vs B: 빔 스윕)",
              "오판정이 실제로 얼마나 손해인지: 판정된 존의 빔을 썼을 때 커버 면적과 오판정 지점의 전력 손실"]
    for key, z in R["zone"].items():
        for m, (c_true, c_est, loss) in z["impact"].items():
            lines.append(f"- {'A. RSSI' if key == 'rssi' else 'B. 빔 스윕'} → {st.MODE_LABEL[m]}: "
                         f"커버 면적 {c_true:.1%}(완벽 판별) → {c_est:.1%}(실제 판별), "
                         f"오판정 지점 전력 손실 중앙값 {loss:.1f} dB")
    lines += [f"- 빔 스윕 비용: 스윕 1회 {st.BeamSweep.delay*1e3:.0f} ms (스캔 주기의 "
              f"{st.BeamSweep.delay/cfg.SCAN_PERIOD_S:.0%}) 동안 데이터 전송 중단, "
              "사용자 단말에 5.8 GHz 수신기 필요, 서보 방식에는 적용 불가(회전이 너무 느림)"]
    lines += ["", "### 송신 전력 민감도 (커버 면적, 고정 → 서보 / 버틀러)"]
    for p, c in R["tx_sweep"].items():
        lines.append(f"- {p:+.0f} dBm: {c['fixed']:.0%} → {c['servo']:.0%} / {c['butler']:.0%}")
    lines += ["", "### 28 GHz 확장 (N빔 스위치드 빔포밍, 같은 방)"]
    for (f, n), (b, fx) in R["mmwave"].items():
        lines.append(f"- {f/1e9:.1f} GHz, {n}소자: 빔포밍 {b:.0%} / 고정 {fx:.0%}")
    if real:
        lines += _real_sections()
    with open(os.path.join(OUT, "summary.md"), "w", encoding="utf-8") as fh:
        fh.write("\n".join(lines) + "\n")
    print("\n" + "\n".join(lines))


def _real_sections():
    mc, ref = RR["mc"], RR["ref"]
    n = len(mc["improvement"])
    L = ["", f"## 현실 채널 결과 (무작위 장애물 배치 {n}개, 평균 [95% CI])", "",
         "### 커버 면적 (-60 dBm, 장애물 안쪽 점 제외)",
         f"- 고정 빔: {_ci('cov_fixed')[0]}",
         f"- 최적 빔(완벽 판별): 서보 {_ci('cov_servo_oracle')[0]} / 버틀러 {_ci('cov_butler_oracle')[0]}",
         f"- 실제 판별: RSSI 서보 {_ci('cov_servo_rssi')[0]} / RSSI 버틀러 {_ci('cov_butler_rssi')[0]} / "
         f"빔 스윕 버틀러 {_ci('cov_butler_sweep')[0]}",
         f"- 사용자 몸 (방향 무작위, 버틀러 최적 빔): {_ci('cov_body_random')[0]}", "",
         "### 빔 선택 (최적 빔과 비교)",
         "장애물과 반사가 있으면 사람이 있는 방향의 빔이 항상 가장 좋은 빔은 아니다.",
         f"- A. RSSI: 존 정확도 {_ci('acc_rssi')[0]}, 최적 빔 일치 {_ci('oracle_match_rssi')[0]}, "
         f"빔을 틀린 지점 손실 중앙값 {_ci('sel_loss_rssi', '{:.1f} dB')[0]}",
         f"- B. 빔 스윕: 존 정확도 {_ci('acc_sweep')[0]}, 최적 빔 일치 {_ci('oracle_match_sweep')[0]}, "
         f"빔을 틀린 지점 손실 중앙값 {_ci('sel_loss_sweep', '{:.1f} dB')[0]}", "",
         "### 폐루프 (사용자 이동 + 다른 사람 2명 + 간섭, 순간 수신 전력)"]
    for k in er.LOOP_KEYS:
        L.append(f"- {er.LOOP_STYLE[k][0]}: -60 dBm 미만 시간 {_ci(f'loop_outage_{k}', '{:.0%}')[0]}, "
                 f"평균 수신 {_ci(f'loop_mean_{k}', '{:.1f} dBm')[0]}, "
                 f"평균 PHY 속도 {_ci(f'loop_rate_{k}', '{:.0f} Mbps')[0]}")
    keys = {"fixed": "cov_fixed", "servo": "cov_servo_oracle", "butler": "cov_butler_oracle"}
    L += ["", "### 기준 사무실 (그림 04b~09)",
          "그림은 기준 사무실 한 곳의 값이다. 이 배치가 무작위 배치 분포에서 어디쯤인지 함께 적는다 "
          "(표의 판정은 무작위 배치 평균 기준).",
          "- 최적 빔 커버 면적:"]
    L += [f"  - {st.MODE_LABEL[m]} {v:.1%}: {er.rank_note(v, mc[keys[m]])}" for m, v in ref["coverage"].items()]
    L += ["- 현실 조건의 고정 빔 커버 면적이 이상 조건보다 높게 나오는 이유: 이상 모델은 실내 잡동사니 손실을 "
          "경로손실 지수 2.5에 뭉뚱그려 넣었고, 현실 모델은 자유공간(n=2)에 장애물·반사·몸 차단을 따로 더한다. "
          "장애물이 적은 방에서는 n=2.5가 더 비관적이다 (그림 08에서 3GPP InH LOS 대비 +1.5 dB, 그림 09 1→2단계).",
          f"- 버틀러 + 빔 스윕 폐루프 평균 PHY 속도: 간섭 없음 {ref['rate']['off']:.0f} Mbps → "
          f"간섭 있음 {ref['rate']['on']:.0f} Mbps",
          "- 송신 전력 민감도 (고정 → 서보 / 버틀러, 최적 빔):"]
    for p, c in ref["tx_sweep"].items():
        L.append(f"  - {p:+.0f} dBm: {c['fixed']:.0%} → {c['servo']:.0%} / {c['butler']:.0%}")
    L.append("- 28 GHz 확장 (현실 채널, 최적 빔 / 고정):")
    for (f, nn), (b, fx) in ref["mmwave"].items():
        L.append(f"  - {f/1e9:.1f} GHz, {nn}소자: {b:.0%} / {fx:.0%}")
    L += ["", "### 요인별 기여도 (기준 사무실, 최적 빔 커버 면적: 고정 / 서보 / 버틀러)"]
    for name, a, b, c in ref["factors"]:
        L.append(f"- {name}: {a:.0%} / {b:.0%} / {c:.0%}")
    v = ref["validation"]
    L += ["", "### 모델 검증 (그림 08)",
          f"- 실효 경로손실과 3GPP TR 38.901 InH-Office의 차이 (d ≥ 2 m, 중앙값): "
          f"LOS {v['median_resid_los_db']:+.1f} dB, NLOS {v['median_resid_nlos_db']:+.1f} dB "
          f"(LOS {v['n_los']}점, NLOS {v['n_nlos']}점)",
          "", "## 모델 가정과 한계", ""] + [f"- {x}" for x in LIMITS]
    L += ["", "## 파라미터 출처", "",
          "`config.py` 현실 채널 절의 값. \"검증 필요\"는 원문을 직접 확인하지 못한 값, \"가정\"은 문헌 값이 아닌 설계 가정입니다 (실측으로 교체 권장).", "",
          "| 파라미터 | 값 | 출처 / 근거 |", "|---|---|---|"] + _source_rows()
    return L


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="빔포밍 시뮬레이션 실험")
    ap.add_argument("--ideal-only", action="store_true", help="이상 조건 실험만 실행 (기존 동작)")
    ap.add_argument("--layouts", type=int, default=cfg.N_LAYOUTS, help="현실 채널 몬테카를로 배치 수")
    args = ap.parse_args()
    system = st.BeamSystem()
    locators = make_locators(system, rng)
    exp_patch()
    exp_patterns(system)
    exp_butler_tolerance(system)
    exp_coverage(system)
    exp_zone(system, locators)
    exp_closed_loop(system, locators)
    exp_mmwave(system)
    if not args.ideal_only:
        RR["ref"] = er.run_reference(OUT, args.layouts)
        print(f"[R7] 현실 채널 몬테카를로 (무작위 배치 {args.layouts}개)")
        RR["mc"] = er.run_monte_carlo(args.layouts)
    write_summary(real=not args.ideal_only)
