"""현실 채널 실험: 배치별 지표, 몬테카를로(무작위 배치 N개), 95% 신뢰구간·판정, 기준 방 그림 04b~09.

main.py가 이상 실험 뒤에 호출한다. 모든 난수는 cfg.REAL_SEED에서 파생한 자체 rng를 쓴다.
"""
import os

import numpy as np
from scipy import stats

import antenna as ant
import channel as ch
import config as cfg
import environment as env
import rooms
import steering as st

TH = cfg.COVERAGE_TH_DBM
LOOP_KEYS = ("fixed", "servo_rssi", "butler_rssi", "butler_sweep")


# ---------------------------------------------------------------- 통계
def ci95(values):
    """평균과 95% 신뢰구간 (t 분포). nan은 제외, 값이 2개 미만이면 lo = hi = 평균."""
    v = np.asarray(values, float)
    v = v[~np.isnan(v)]
    if len(v) == 0:
        return (np.nan, np.nan, np.nan)
    m = float(v.mean())
    if len(v) < 2:
        return (m, m, m)
    h = float(stats.t.ppf(0.975, len(v) - 1) * v.std(ddof=1) / np.sqrt(len(v)))
    return (m, m - h, m + h)


def verdict(lo, hi, threshold, higher_is_better=True):
    """신뢰구간 전체가 통과 쪽 → 통과, 전체가 미달 쪽 → 미달, 걸치면 경계."""
    if higher_is_better:
        ok, bad = lo >= threshold, hi < threshold
    else:
        ok, bad = hi <= threshold, lo > threshold
    return "✅ 통과" if ok else ("❌ 미달" if bad else "⚠️ 경계")


def frac_ge(P, th=TH):
    """nan(장애물 안)을 뺀 점 중 th 이상인 비율."""
    P = np.asarray(P, float)
    ok = ~np.isnan(P)
    return float(np.mean(P[ok] >= th)) if np.any(ok) else np.nan


def improvement(m):
    """커버 면적 개선율 = 실제 판정 3방식 중 최솟값 / 고정 빔 − 1 (고정 빔 커버 면적이 0이면 nan)."""
    worst = min(m["cov_servo_rssi"], m["cov_butler_rssi"], m["cov_butler_sweep"])
    return worst / m["cov_fixed"] - 1 if m["cov_fixed"] > 0 else np.nan


def rank_note(ref, values):
    """기준 방 값이 무작위 배치 분포의 어디쯤인지 한 줄로."""
    v = np.asarray(values, float)
    v = v[~np.isnan(v)]
    rng = f"(범위 {v.min():.1%}~{v.max():.1%})"
    k = int(np.sum(v < ref))
    where = "모두보다 높음" if k == len(v) else ("모두보다 낮음" if k == 0 else f"중 {k}개보다 높음")
    return f"무작위 배치 {len(v)}개 {where} {rng}"


# ---------------------------------------------------------------- 배치별 지표
def make_real_locators(system, room, rng):
    field = env.RealRssiField(room, rng)
    clf = env.ZoneClassifier().fit(field, rng)
    return {"rssi": env.RssiLocator(field, clf, drop_prob=cfg.RSSI_DROP_PROB, rng=rng),
            "sweep": st.BeamSweep(system, rng)}


def _static_maps(system, locs, x, y, rng):
    """격자점(장애물 밖)에서 방식별 빔 전력, 오라클, 판정 결과."""
    paths = system.channel.paths(x, y)
    allp = {m: np.stack([system.rx_power(m, x, y, s, paths=paths) for s in system.beam_states(m)], -1)
            for m in ("servo", "butler")}
    pz = {"rssi": locs["rssi"].predict_static(x, y), "sweep": locs["sweep"].predict_static(x, y)}
    facing = rng.uniform(-180, 180, x.shape)
    body = np.stack([system.rx_power("butler", x, y, s, paths=paths, blockers=ch.Blockers(facing_deg=facing))
                     for s in system.beam_states("butler")], -1).max(-1)
    return dict(paths=paths, fixed=system.rx_power("fixed", x, y, 0, paths=paths), allp=allp, pz=pz, body=body)


def _pick(allp, idx):
    return np.take_along_axis(allp, np.asarray(idx)[..., None], -1)[..., 0]


def evaluate_layout(room, seed, res=0.2, closed_loop=True):
    """한 배치의 지표 dict. 비율은 장애물 안 격자점을 뺀 값."""
    rng = np.random.default_rng(seed)
    system = st.BeamSystem(channel=ch.RealChannel(room, rng=rng))
    _, _, X, Y = env.room_grid(res)
    ok = ~room.inside_any(X, Y)
    x, y = X[ok], Y[ok]
    tz = env.true_zone(x, y)
    locs = make_real_locators(system, room, rng)
    s = _static_maps(system, locs, x, y, rng)
    oracle = {m: s["allp"][m].max(-1) for m in s["allp"]}
    oidx = s["allp"]["butler"].argmax(-1)
    out = dict(cov_fixed=frac_ge(s["fixed"]),
               cov_servo_oracle=frac_ge(oracle["servo"]), cov_butler_oracle=frac_ge(oracle["butler"]),
               cov_servo_rssi=frac_ge(_pick(s["allp"]["servo"], s["pz"]["rssi"])),
               cov_butler_rssi=frac_ge(_pick(s["allp"]["butler"], s["pz"]["rssi"])),
               cov_butler_sweep=frac_ge(_pick(s["allp"]["butler"], s["pz"]["sweep"])),
               cov_body_random=frac_ge(s["body"]))
    for key in ("rssi", "sweep"):
        pz = s["pz"][key]
        out[f"acc_{key}"] = float(np.mean(pz == tz))
        out[f"oracle_match_{key}"] = float(np.mean(pz == oidx))
        miss = pz != oidx
        loss = (oracle["butler"] - _pick(s["allp"]["butler"], pz))[miss]
        out[f"sel_loss_{key}"] = float(np.median(loss)) if loss.size else 0.0
    out["improvement"] = improvement(out)
    if closed_loop:
        out.update(_loop_metrics(system, locs, room, rng))
    return out


def run_loops(system, locs, rng):
    crowd = ch.Crowd(rng)
    return {k: st.simulate_closed_loop(system, locs[k], crowd=crowd, rng=rng) for k in ("rssi", "sweep")}


def _loop_series(r):
    """폐루프 결과 → {LOOP_KEYS: (rx, rate)}."""
    return {"fixed": (r["rssi"]["rx"]["fixed"], r["rssi"]["rate"]["fixed"]),
            "servo_rssi": (r["rssi"]["rx"]["servo"], r["rssi"]["rate"]["servo"]),
            "butler_rssi": (r["rssi"]["rx"]["butler"], r["rssi"]["rate"]["butler"]),
            "butler_sweep": (r["sweep"]["rx"]["butler"], r["sweep"]["rate"]["butler"])}


def _loop_metrics(system, locs, room, rng):
    r = run_loops(system, locs, rng)
    pos = r["rssi"]["pos"]
    ok = ~room.inside_any(pos[:, 0], pos[:, 1])        # 기본 경로가 장애물을 지나는 구간은 제외
    out = {}
    for k, (rx, rate) in _loop_series(r).items():
        out[f"loop_outage_{k}"] = float(np.mean(rx[ok] < TH))
        out[f"loop_mean_{k}"] = float(np.mean(rx[ok]))
        out[f"loop_rate_{k}"] = float(np.mean(rate[ok]))
    mx = lambda v: float(np.max(v)) if v else np.nan
    out["lat_servo_max"] = mx(r["rssi"]["latency"]["servo"])
    out["lat_butler_max"] = mx(r["rssi"]["latency"]["butler"])
    out["lat_sweep_max"] = mx(r["sweep"]["latency"]["butler"])
    for k in ("rssi", "sweep"):
        out[f"track_acc_{k}"] = float(np.mean(r[k]["true_zone"] == r[k]["est_zone"]))
    return out


def run_monte_carlo(n_layouts=cfg.N_LAYOUTS, closed_loop=True):
    """배치 i = rooms.random_room(default_rng(REAL_SEED + i)), 평가 seed = REAL_SEED + 1000 + i."""
    acc = {}
    for i in range(n_layouts):
        room = rooms.random_room(np.random.default_rng(cfg.REAL_SEED + i))
        m = evaluate_layout(room, cfg.REAL_SEED + 1000 + i, closed_loop=closed_loop)
        for k, v in m.items():
            acc.setdefault(k, []).append(v)
        print(f"  배치 {i + 1}/{n_layouts} 완료", flush=True)
    return acc


# ---------------------------------------------------------------- 그림 (기준 방)
MAT_COLOR = {"concrete": "#7f7f7f", "glass": "#9ecae1", "metal": "#333333", "wood": "#8c564b",
             "plasterboard": "#d9d9d9"}
SWEEP_COLOR = "#9467bd"
LOOP_STYLE = {"fixed": (st.MODE_LABEL["fixed"], st.MODE_COLOR["fixed"]),
              "servo_rssi": (st.MODE_LABEL["servo"] + " + RSSI", st.MODE_COLOR["servo"]),
              "butler_rssi": (st.MODE_LABEL["butler"] + " + RSSI", st.MODE_COLOR["butler"]),
              "butler_sweep": (st.MODE_LABEL["butler"] + " + 빔 스윕", SWEEP_COLOR)}


def _plt():
    import matplotlib.pyplot as plt
    return plt


def draw_room(ax, room, anchors=True):
    from matplotlib.patches import Rectangle
    for b in room.boxes:
        ax.add_patch(Rectangle((b.x0, b.y0), b.x1 - b.x0, max(b.y1 - b.y0, 0.05), color=MAT_COLOR[b.material],
                               ec="k", lw=0.6, zorder=3))
    x0, x1 = cfg.ROOM_X
    y1 = cfg.ROOM_Y[1]
    ax.plot([x0, x0, x1, x1], [0, y1, y1, 0], c="k", lw=3, zorder=4)
    if anchors:
        ax.plot(*cfg.ANCHORS.T, "r^", ms=9, zorder=5, label="ESP32 앵커")
    ax.plot(0, cfg.ROOM_Y[0], "ws", ms=9, mec="k", zorder=5, label="빔 안테나")
    ax.set(xlim=(x0 - 0.2, x1 + 0.2), ylim=(0, y1 + 0.2), aspect="equal", xlabel="x [m]")


def _save(fig, out_dir, name):
    fig.savefig(os.path.join(out_dir, name))
    _plt().close(fig)
    print("  저장:", name)


def _ref_system(room, seed=cfg.REAL_SEED, **kw):
    return st.BeamSystem(channel=ch.RealChannel(room, rng=np.random.default_rng(seed), **kw))


def _oracle_cov(system, x, y, blockers=None):
    paths = system.channel.paths(x, y) if system.channel.realistic else None
    cov = {}
    for m in st.MODES:
        p = np.stack([system.rx_power(m, x, y, s, paths=paths, blockers=blockers)
                      for s in system.beam_states(m)], -1).max(-1)
        cov[m] = frac_ge(p)
    return cov


def fig_coverage(room, out_dir):
    plt = _plt()
    system = _ref_system(room)
    xs, ys, X, Y = env.room_grid()
    fig, ax = plt.subplots(1, 3, figsize=(16, 5), sharey=True)
    cov = {}
    cmap = plt.get_cmap("viridis").copy()
    cmap.set_bad("#cccccc")
    for a, m in zip(ax, st.MODES):
        P = system.coverage_map(m, X, Y) if m == "fixed" else system.oracle_map(m, X, Y)[0]
        cov[m] = frac_ge(P)
        im = a.pcolormesh(xs, ys, np.ma.masked_invalid(P), vmin=-80, vmax=-40, cmap=cmap, shading="auto")
        a.contour(xs, ys, np.nan_to_num(P, nan=-200), [TH], colors="w", linewidths=1.5)
        draw_room(a, room)
        a.set_title(f"{st.MODE_LABEL[m]}: {cov[m]:.1%}")
    ax[0].set_ylabel("y [m]")
    ax[0].legend(loc="upper left", fontsize=8)
    fig.colorbar(im, ax=ax, label="국소 평균 수신 전력 [dBm]", shrink=0.8)
    fig.suptitle(f"현실 채널 (기준 사무실, 최적 빔) — ≥{TH:.0f} dBm 커버 면적. 장애물 투과 + 벽 1차 반사 + 확산 산란, 회색 = 장애물 안")
    _save(fig, out_dir, "04b_coverage_maps_realistic.png")
    return cov


def fig_zone(room, out_dir):
    plt = _plt()
    rng = np.random.default_rng(cfg.REAL_SEED + 1)
    system = st.BeamSystem(channel=ch.RealChannel(room, rng=rng))
    locs = make_real_locators(system, room, rng)
    xs, ys, X, Y = env.room_grid(0.2)
    ok = ~room.inside_any(X, Y)
    x, y = X[ok], Y[ok]
    tz = env.true_zone(x, y)
    s = _static_maps(system, locs, x, y, rng)
    oidx = s["allp"]["butler"].argmax(-1)
    fig, ax = plt.subplots(1, 2, figsize=(15, 6), sharey=True)
    for a, key in zip(ax, ("rssi", "sweep")):
        pz = s["pz"][key]
        Z = np.full(X.shape, np.nan)
        Z[ok] = pz
        a.pcolormesh(xs, ys, np.ma.masked_invalid(Z), cmap="tab10", vmin=0, vmax=9, alpha=0.5, shading="auto")
        zw, bw = pz != tz, pz != oidx
        a.plot(x[zw], y[zw], "kx", ms=3, label=f"존 틀림 {np.mean(zw):.0%}")
        a.plot(x[bw], y[bw], "o", mfc="none", mec="m", ms=4, label=f"빔 틀림 (최적 빔과 다름) {np.mean(bw):.0%}")
        for e in cfg.ZONE_EDGES_DEG[1:-1]:
            a.plot([0, 12 * np.sin(np.radians(e))], [0, 12 * np.cos(np.radians(e))], "k--", lw=1)
        draw_room(a, room, anchors=key == "rssi")
        name = locs[key].name
        a.set_title(f"{'A' if key == 'rssi' else 'B'}. {name} — 존 정확도 {np.mean(~zw):.1%}, "
                    f"최적 빔 일치 {np.mean(~bw):.1%}")
        a.legend(loc="upper left", fontsize=8)
    ax[0].set_ylabel("y [m]")
    fig.suptitle("현실 채널 판정 지도: 위치(존)를 맞혀도 빔을 틀릴 수 있고, 존을 틀려도 빔은 맞을 수 있다")
    _save(fig, out_dir, "05b_zone_accuracy_realistic.png")


def fig_closed_loop(room, out_dir):
    plt = _plt()
    rng = np.random.default_rng(cfg.REAL_SEED + 2)
    system = st.BeamSystem(channel=ch.RealChannel(room, rng=rng))
    locs = make_real_locators(system, room, rng)
    r = run_loops(system, locs, rng)
    t = r["rssi"]["t"]
    fig, ax = plt.subplots(2, 1, figsize=(13, 8), sharex=True, gridspec_kw={"height_ratios": [2, 1.2]})
    blocked = r["sweep"]["blocked"]
    for a in ax:
        a.fill_between(t, 0, 1, where=blocked, transform=a.get_xaxis_transform(), color="0.85",
                       label="다른 사람이 직접 경로를 가림")
    for k, (rx, rate) in _loop_series(r).items():
        label, color = LOOP_STYLE[k]
        ax[0].plot(t, rx, c=color, lw=0.8, label=f"{label} (-60 dBm 미만 {np.mean(rx < TH):.0%})")
        ax[1].plot(t, rate, c=color, lw=0.8, label=f"{label} (평균 {rate.mean():.0f} Mbps)")
    ax[0].axhline(TH, c="k", ls="--", lw=0.8)
    ax[0].set(ylabel="순간 수신 전력 [dBm]", ylim=(-100, -30),
              title="현실 채널 폐루프: 소규모 페이딩 + 사용자 몸·다른 사람 차단 + 간섭")
    ax[1].set(ylabel="PHY 속도 [Mbps]", xlabel="시간 [s]")
    for a in ax:
        a.legend(fontsize=8, loc="lower left")
        a.grid(alpha=0.3)
    _save(fig, out_dir, "06b_closed_loop_realistic.png")
    rate, on = r["sweep"]["rate"]["butler"], r["sweep"]["interf_on"]
    return {"off": float(rate[~on].mean()), "on": float(rate[on].mean())}


def _beam_cov(room, freq, n, x, y, seed):
    """N소자 스위치드 빔(오라클) / 고정 빔 커버 면적 (현실 채널, 국소 평균)."""
    c = ch.RealChannel(room, freq, rng=np.random.default_rng(seed))
    eff = ant.design_patch(cfg.SUBSTRATES[cfg.FINAL_SUBSTRATE])["efficiency"]
    tab = np.arange(-180, 180.01, 0.1)
    front = np.abs(tab) <= 90
    paths = c.paths(x, y)
    base = c.base_dbm(paths, cfg.TX_POWER_DBM)

    def power(w, loss):
        g = ant.gain_pattern_dbi(w, tab, eff, loss, freq=freq, null_fill_db=c.null_fill_db)
        mean_g = 10 * np.log10(np.mean(10 ** (g[front] / 10)))
        gp = np.interp((paths.az_dep + 180) % 360 - 180, tab, g)
        return ch.combine_dbm(base + gp, None, c.diffuse_dbm(paths, cfg.TX_POWER_DBM, mean_g), None, False)

    best = np.max([power(ant.steering_weights(a, n, freq), cfg.BUTLER_LOSS_DB)
                   for a in ant.nxn_butler_angles(n)], axis=0)
    fixed = power(ant.steering_weights(0, n, freq), cfg.SPLITTER_LOSS_DB)
    return frac_ge(best), frac_ge(fixed)


def fig_mmwave(room, out_dir):
    plt = _plt()
    _, _, X, Y = env.room_grid(0.2)
    ok = ~room.inside_any(X, Y)
    x, y = X[ok], Y[ok]
    out = {(cfg.FREQ, 4): _beam_cov(room, cfg.FREQ, 4, x, y, cfg.REAL_SEED + 3)}
    ns = [4, 8, 16, 32, 64]
    for n in ns:
        out[(cfg.FREQ_MMWAVE, n)] = _beam_cov(room, cfg.FREQ_MMWAVE, n, x, y, cfg.REAL_SEED + 3)
    fig, ax = plt.subplots(figsize=(9, 4.5))
    ax.plot(ns, [out[(cfg.FREQ_MMWAVE, n)][0] * 100 for n in ns], "o-", c="C3", label="28 GHz, N빔 스위치드 빔포밍")
    ax.plot(ns, [out[(cfg.FREQ_MMWAVE, n)][1] * 100 for n in ns], "s--", c="gray", label="28 GHz, 고정 빔")
    ax.axhline(out[(cfg.FREQ, 4)][0] * 100, c="C0", ls=":",
               label=f"5.8 GHz 4소자 (본 시제품) {out[(cfg.FREQ, 4)][0]:.0%}")
    ax.set(xscale="log", xticks=ns, xticklabels=ns, xlabel="배열 소자 수 N", ylabel=f"≥{TH:.0f} dBm 커버 면적 [%]",
           title="28 GHz 확장 (현실 채널): 재질 손실이 주파수와 함께 커진다")
    ax.grid(alpha=0.3)
    ax.legend()
    _save(fig, out_dir, "07b_mmwave_scaling_realistic.png")
    return out


def inh_pl(d, fc_ghz, los):
    """3GPP TR 38.901 Table 7.4.1-1 InH-Office 경로손실 [dB] (d: 2D 거리로 근사)."""
    pl_los = 32.4 + 17.3 * np.log10(d) + 20 * np.log10(fc_ghz)
    if los:
        return pl_los
    return np.maximum(pl_los, 38.3 * np.log10(d) + 17.30 + 24.9 * np.log10(fc_ghz))


def p1238_pl(d, f_hz, n=cfg.P1238_OFFICE_N):
    return 20 * np.log10(f_hz / 1e6) + n * np.log10(d) - 28


def fig_validation(out_dir, n_layouts=cfg.N_LAYOUTS):
    plt = _plt()
    layouts = [rooms.reference_room()] + [rooms.random_room(np.random.default_rng(cfg.REAL_SEED + i))
                                          for i in range(n_layouts)]
    _, _, X, Y = env.room_grid(0.5)
    D, PL, LOS = [], [], []
    for i, room in enumerate(layouts):
        c = ch.RealChannel(room, rng=np.random.default_rng(cfg.REAL_SEED + 500 + i))
        ok = ~room.inside_any(X, Y)
        p = c.paths(X[ok], Y[ok])
        rx = ch.combine_dbm(c.base_dbm(p, 0.0), None, c.diffuse_dbm(p, 0.0, 0.0), None, False)
        D.append(p.length[..., 0])
        PL.append(-rx)
        LOS.append(p.loss_db[..., 0] <= 3.0)
    D, PL, LOS = map(np.concatenate, (D, PL, LOS))
    fc = cfg.FREQ / 1e9
    far = D >= 2.0
    res = {"median_resid_los_db": float(np.median(PL[far & LOS] - inh_pl(D[far & LOS], fc, True))),
           "median_resid_nlos_db": float(np.median(PL[far & ~LOS] - inh_pl(D[far & ~LOS], fc, False)))
           if np.any(far & ~LOS) else np.nan,
           "n_los": int(np.sum(LOS)), "n_nlos": int(np.sum(~LOS))}
    fig, ax = plt.subplots(figsize=(10, 6))
    ax.scatter(D[LOS], PL[LOS], s=4, alpha=0.3, c="C0", label=f"본 모델 LOS ({res['n_los']}점)")
    ax.scatter(D[~LOS], PL[~LOS], s=4, alpha=0.5, c="C3", label=f"본 모델 NLOS ({res['n_nlos']}점)")
    d = np.linspace(0.5, 12, 200)
    ax.plot(d, inh_pl(d, fc, True), "b-", lw=2, label="3GPP TR 38.901 InH-Office LOS")
    ax.plot(d, inh_pl(d, fc, False), "r-", lw=2, label="3GPP TR 38.901 InH-Office NLOS")
    ax.plot(d, p1238_pl(d, cfg.FREQ), "k--", lw=1.5, label=f"ITU-R P.1238 사무실 (N={cfg.P1238_OFFICE_N})")
    ax.plot(d, env.path_loss_db(d, cfg.FREQ, cfg.PL_EXP), "g:", lw=1.5, label="기존 이상 모델 (n=2.5)")
    ax.set(xscale="log", xlabel="AP–수신점 거리 [m]", ylabel="실효 경로손실 (0 dBi 안테나) [dB]",
           title=f"모델 검증 — 기준 방 + 무작위 배치 {n_layouts}개, 5.8 GHz. 잔차 중앙값(d ≥ 2 m): "
                 f"LOS {res['median_resid_los_db']:+.1f} dB, NLOS {res['median_resid_nlos_db']:+.1f} dB")
    ax.grid(alpha=0.3, which="both")
    ax.legend(fontsize=8)
    _save(fig, out_dir, "08_model_validation.png")
    return res


def fig_factors(room, out_dir, rate):
    plt = _plt()
    _, _, X, Y = env.room_grid(0.2)
    ok = ~room.inside_any(X, Y)
    x, y = X[ok], Y[ok]
    facing = np.random.default_rng(cfg.REAL_SEED + 4).uniform(-180, 180, x.shape)
    empty = rooms.empty_room()
    steps = [("이상 (n=2.5)", st.BeamSystem(), None),
             ("자유공간 LOS (n=2)", _ref_system(empty, reflections=False, diffuse=False), None),
             ("+ 장애물", _ref_system(room, reflections=False, diffuse=False), None),
             ("+ 벽 반사", _ref_system(room, diffuse=False), None),
             ("+ 확산 산란", _ref_system(room), None),
             ("+ 사용자 몸 (방향 무작위)", _ref_system(room), ch.Blockers(facing_deg=facing))]
    factors = []
    for name, system, bl in steps:
        c = _oracle_cov(system, x, y, bl)
        factors.append((name, c["fixed"], c["servo"], c["butler"]))
    fig, (a, b) = plt.subplots(1, 2, figsize=(15, 5), gridspec_kw={"width_ratios": [3, 1]})
    w = 0.27
    idx = np.arange(len(factors))
    for j, m in enumerate(st.MODES):
        v = [f[1 + j] * 100 for f in factors]
        a.bar(idx + (j - 1) * w, v, w, color=st.MODE_COLOR[m], label=st.MODE_LABEL[m])
        for i, vv in enumerate(v):
            a.text(i + (j - 1) * w, vv + 1, f"{vv:.0f}", ha="center", fontsize=7)
    a.set(xticks=idx, ylim=(0, 105), ylabel=f"≥{TH:.0f} dBm 커버 면적 [%] (최적 빔)",
          title="요인별 기여도 (기준 사무실): 현실 요소를 하나씩 더할 때")
    a.set_xticklabels([f[0] for f in factors], fontsize=8)
    a.legend()
    a.grid(alpha=0.3, axis="y")
    b.bar(["간섭 없음", "간섭 있음"], [rate["off"], rate["on"]], color=["C2", "C3"])
    b.set(ylabel="평균 PHY 속도 [Mbps]", title="버틀러 + 빔 스윕 폐루프")
    for i, v in enumerate((rate["off"], rate["on"])):
        b.text(i, v + 1, f"{v:.0f}", ha="center")
    _save(fig, out_dir, "09_factor_breakdown.png")
    return factors


def tx_sweep(room):
    system = _ref_system(room)
    _, _, X, Y = env.room_grid(0.2)
    ok = ~room.inside_any(X, Y)
    x, y = X[ok], Y[ok]
    paths = system.channel.paths(x, y)
    best = {m: np.stack([system.rx_power(m, x, y, s, paths=paths) for s in system.beam_states(m)], -1).max(-1)
            for m in st.MODES}
    return {cfg.TX_POWER_DBM + dp: {m: frac_ge(best[m] + dp) for m in st.MODES} for dp in (-10, -5, 0, 5, 10)}


def run_reference(out_dir, n_layouts=cfg.N_LAYOUTS):
    """기준 방으로 그림 04b, 05b, 06b, 07b, 08, 09를 저장하고 요약용 값을 돌려준다."""
    room = rooms.reference_room()
    print("[R1] 현실 채널 커버리지 지도 (기준 사무실)")
    out = {"coverage": fig_coverage(room, out_dir)}
    print("[R2] 현실 채널 존 판별 지도")
    fig_zone(room, out_dir)
    print("[R3] 현실 채널 폐루프")
    out["rate"] = fig_closed_loop(room, out_dir)
    print("[R4] 28 GHz 확장 (현실 채널)")
    out["mmwave"] = fig_mmwave(room, out_dir)
    print("[R5] 모델 검증 (3GPP InH, ITU-R P.1238)")
    out["validation"] = fig_validation(out_dir, n_layouts)
    print("[R6] 요인별 기여도")
    out["factors"] = fig_factors(room, out_dir, out["rate"])
    out["tx_sweep"] = tx_sweep(room)
    return out
