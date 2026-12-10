"""전시용 자동 실행 모드 — 전체화면에서 4개 장면을 무한 반복한다.

    python exhibit.py                  # 전체화면 전시 모드
    python exhibit.py --windowed       # 창 모드 (리허설용)
    python exhibit.py --snapshot shots # 각 장면을 PNG로 저장하고 종료 (포스터/점검용)
    python exhibit.py --no-interact    # 관람객 조작 끄기 (자동 반복만)

조작: Space 일시정지 · ←/→ 장면 이동 · T 체험 모드 · F 전체화면 전환 · Esc/Q 종료
매 회차마다 사용자 이동 경로를 새로 만들어 시뮬레이션을 실제로 다시 돌린다 (녹화 영상이 아님).

관람객 체험: 자동 반복 중 화면을 터치(클릭)하면 '직접 해보기' 장면으로 넘어간다.
방 안을 터치해 사람을 옮기고, 빔 방식·위치 판별·송신 전력·실내 환경·재생 속도를 바꿀 수 있다.
일정 시간(--idle, 기본 60초) 조작이 없으면 자동 반복으로 돌아간다.
"""
import argparse
import os
import sys
import time

import matplotlib
import numpy as np

ap = argparse.ArgumentParser(description="빔포밍 시뮬레이션 전시 모드")
ap.add_argument("--windowed", action="store_true", help="전체화면 대신 창으로 실행")
ap.add_argument("--speed", type=float, default=1.5, help="실시간 추적 장면 재생 배속")
ap.add_argument("--snapshot", metavar="DIR", help="장면별 PNG 저장 후 종료")
ap.add_argument("--idle", type=float, default=60.0, help="체험 모드에서 자동 반복으로 돌아가기까지 무조작 시간 [s]")
ap.add_argument("--no-interact", action="store_true", help="관람객 터치/클릭 조작 끄기")
args = ap.parse_args()
if args.snapshot:
    matplotlib.use("Agg")

import matplotlib.pyplot as plt                                    # noqa: E402
from matplotlib import font_manager                                # noqa: E402
from matplotlib.patches import Circle, FancyArrowPatch, FancyBboxPatch, Polygon, Rectangle  # noqa: E402
from matplotlib.transforms import Bbox                             # noqa: E402

import antenna as ant                                              # noqa: E402
import config as cfg                                               # noqa: E402
import environment as env                                          # noqa: E402
import steering as st                                              # noqa: E402

# ------------------------------------------------------------------ 스타일
BG, PANEL, FG, DIM, LINE = "#0d1117", "#161b22", "#e6edf3", "#8b949e", "#30363d"
GOOD, BAD = "#3fb950", "#f85149"
COLOR = {"fixed": "#9ea7b3", "servo": "#58a6ff", "butler": "#ff7b72", "sweep": "#d2a8ff"}
TH = cfg.COVERAGE_TH_DBM


def pick_korean_font():
    names = {f.name for f in font_manager.fontManager.ttflist}
    for cand in ("Malgun Gothic", "NanumGothic", "NanumBarunGothic", "Noto Sans CJK KR",
                 "Noto Sans KR", "AppleGothic"):
        if cand in names:
            return cand
    print("경고: 한글 글꼴을 찾지 못했습니다 (라즈베리파이: sudo apt install fonts-nanum)")
    return "DejaVu Sans"


plt.rcParams.update({
    "font.family": pick_korean_font(), "axes.unicode_minus": False, "toolbar": "None",
    "figure.facecolor": BG, "axes.facecolor": BG, "savefig.facecolor": BG,
    "text.color": FG, "axes.labelcolor": FG, "axes.edgecolor": LINE,
    "xtick.color": DIM, "ytick.color": DIM, "grid.color": LINE, "font.size": 13,
})
for k in ("back", "forward", "pan", "quit", "home", "save", "zoom", "grid", "grid_minor",
          "yscale", "xscale", "copy", "quit_all"):
    if f"keymap.{k}" in plt.rcParams:
        plt.rcParams[f"keymap.{k}"] = []


def fade(t, t0, dur=0.6):
    return float(np.clip((t - t0) / dur, 0, 1))


def room_axes(ax, title=""):
    for e in cfg.ZONE_EDGES_DEG[1:-1]:
        ax.plot([0, 12 * np.sin(np.radians(e))], [0, 12 * np.cos(np.radians(e))], ":",
                c="w", lw=0.8, alpha=0.6)
    ax.plot(0, cfg.ROOM_Y[0], "s", c="w", ms=10, mec="k")
    ax.set(xlim=cfg.ROOM_X, ylim=cfg.ROOM_Y, xticks=[], yticks=[])
    return ax.set_title(title, fontsize=15, pad=8)


# ------------------------------------------------------------------ 모델 (시뮬레이션 엔진)
class Model:
    def __init__(self):
        print("시뮬레이션 준비 중...")
        self.rng = np.random.default_rng(cfg.RNG_SEED)
        self.system = st.BeamSystem()
        self.field = env.RssiField(self.rng)
        self.clf = env.ZoneClassifier().fit(self.field, self.rng)
        self.sweep = st.BeamSweep(self.system, self.rng)
        self.beams, self.beam_angles, self.port_phase = ant.butler_beams()
        self.xs, self.ys, self.X, self.Y = env.room_grid(0.2)
        self.AZ = env.azimuth_deg(self.X, self.Y)
        self.cov_maps = {m: self.system.coverage_map(m, self.X, self.Y) for m in st.MODES}
        self.cov = {m: np.mean(p >= TH) for m, p in self.cov_maps.items()}
        self.array_gain = self.system.gain("fixed", 0, 0) + cfg.SPLITTER_LOSS_DB
        self.s11 = ant.patch_s11_db(self.system.design, np.array([cfg.FREQ]))[0][0]
        self.servo_worst = st.servo_worst_case_latency(self.system)
        self._zone_stats()
        self.run_no, self.runs, self.last = 0, [], None

    def _zone_stats(self, n_seeds=6):
        tz = env.true_zone(self.X, self.Y).ravel()
        x, y = self.X.ravel(), self.Y.ravel()
        acc = {"rssi": [], "sweep": []}
        for s in range(n_seeds):
            rng = np.random.default_rng(100 + s)
            field = env.RssiField(rng)
            acc["rssi"].append(np.mean(
                env.RssiLocator(field, env.ZoneClassifier().fit(field, rng)).predict_static(x, y) == tz))
            acc["sweep"].append(np.mean(st.BeamSweep(self.system, rng).predict_static(x, y) == tz))
        self.zone_acc = {k: np.mean(v) for k, v in acc.items()}
        pz = self.sweep.predict_static(x, y)
        p_est = self.system.coverage_map("butler", self.X, self.Y, zone_map=pz.reshape(self.X.shape))
        self.sweep_loss = np.median((self.cov_maps["butler"] - p_est).ravel()[pz != tz])

    def power_map(self, mode, state):
        return env.received_power_dbm(self.X, self.Y, self.system.gain(mode, self.AZ, state))

    def new_scenario(self):
        """새 이동 경로로 폐루프 시뮬레이션 실행 (RSSI 판정 / 빔 스윕 판정)."""
        self.run_no += 1
        prng = np.random.default_rng([self.run_no, int(time.time())])
        pts = [prng.uniform([-5, 1.2], [5, 9.3])]
        while len(pts) < 7:
            p = prng.uniform([-5, 1.2], [5, 9.3])
            if np.hypot(*(p - pts[-1])) > 3:
                pts.append(p)
        path = np.array(pts)
        res = st.simulate_closed_loop(self.system, env.RssiLocator(self.field, self.clf), path)
        sw = st.simulate_closed_loop(self.system, self.sweep, path)
        rx = {"fixed": res["rx"]["fixed"], "servo": res["rx"]["servo"],
              "butler": res["rx"]["butler"], "sweep": sw["rx"]["butler"]}
        lat = res["latency"]["butler"] + sw["latency"]["butler"]
        self.last = dict(res=res, sw=sw, rx=rx,
                         ok={k: np.mean(v >= TH) for k, v in rx.items()},
                         lat_max=max(lat) if lat else 0.0)
        self.runs.append(self.last["ok"])
        return self.last


# ------------------------------------------------------------------ 장면
class Scene:
    title, duration = "", 10.0

    def build(self, fig, model):
        pass

    def update(self, t):
        pass


class IntroScene(Scene):
    title, duration = "개요", 13.0

    def build(self, fig, m):
        self.items = []
        a = lambda art, t0: self.items.append((art, t0)) or art
        a(fig.text(0.5, 0.78, "빔포밍으로 무선 음영지역 없애기", ha="center", fontsize=46,
                   weight="bold"), 0.0)
        a(fig.text(0.5, 0.71, "6G 스위치드 빔포밍 개념 검증  ·  5.8 GHz 축소 시뮬레이션", ha="center",
                   fontsize=22, color=DIM), 0.4)
        ax = fig.add_axes([0.04, 0.24, 0.92, 0.40])
        ax.set(xlim=(0, 100), ylim=(0, 40))
        ax.axis("off")
        boxes = [("① 사용자 태그", "위치 신호(WiFi) 송신", COLOR["fixed"]),
                 ("② ESP32 앵커 ×3", "신호 세기(RSSI) 수집", "#f0b72f"),
                 ("③ 제어 호스트", "사용자 구역(존) 판별", COLOR["sweep"]),
                 ("④ 빔 안테나", "그 방향으로 빔 전환", COLOR["butler"])]
        self.centers = [12.5, 37.5, 62.5, 87.5]
        for i, ((h, sub, c), x) in enumerate(zip(boxes, self.centers)):
            t0 = 1.5 + 1.3 * i
            a(ax.add_patch(FancyBboxPatch((x - 9.5, 13), 19, 16, boxstyle="round,pad=0.4,rounding_size=2",
                                          fc=PANEL, ec=c, lw=3)), t0)
            a(ax.text(x, 23.5, h, ha="center", va="center", fontsize=21, weight="bold", color=c), t0)
            a(ax.text(x, 17.5, sub, ha="center", va="center", fontsize=16), t0)
            if i < 3:
                a(ax.add_patch(FancyArrowPatch((x + 10.3, 21), (x + 14.7, 21), arrowstyle="-|>",
                                               mutation_scale=28, color=DIM, lw=2.5)), t0 + 0.6)
        a(ax.text(87.5, 6, "기계식: 서보 모터로 회전\n전자식: 버틀러 매트릭스 + RF 스위치",
                  ha="center", va="center", fontsize=15, color=DIM), 6.5)
        self.dot = ax.add_patch(Circle((0, 0), 1.1, color="w", alpha=0, zorder=0.5))   # 상자 뒤로 지나감
        a(fig.text(0.5, 0.15, "6G가 쓰는 고주파(mmWave)는 직진성이 강해 음영지역이 생기기 쉽습니다.\n"
                              "사용자 위치를 파악해 빔을 그쪽으로 돌리면 같은 전력으로 더 넓은 곳을 커버할 수 있습니다.",
                   ha="center", fontsize=19, linespacing=1.6), 8.0)

    def update(self, t):
        for art, t0 in self.items:
            art.set_alpha(fade(t, t0))
        if t > 7.0:                                     # 신호 흐름을 나타내는 점
            u = ((t - 7.0) / 3.0) % 1.0
            self.dot.center = (self.centers[0] + 10 + u * 65, 21)
            self.dot.set_alpha(0.9)


class BeamScene(Scene):
    title, duration = "빔 조향 원리", 18.0
    FLOOR = -15

    def build(self, fig, m):
        self.m = m
        self.head = fig.text(0.5, 0.855, "", ha="center", fontsize=26, weight="bold")
        self.sub = fig.text(0.5, 0.81, "", ha="center", fontsize=17, color=DIM)
        self.az = np.arange(-90, 90.5, 0.5)
        pax = fig.add_axes([0.03, 0.12, 0.33, 0.62], projection="polar")
        pax.set_theta_zero_location("N")
        pax.set_theta_direction(-1)
        pax.set_thetamin(-90)
        pax.set_thetamax(90)
        pax.set_rlim(self.FLOOR, 13)
        pax.set_rticks([-10, 0, 10])
        pax.tick_params(colors=DIM, labelsize=11)
        pax.grid(color=LINE)
        pax.set_title("방사 패턴 (이득 dBi)", fontsize=16, pad=10)
        self.pline, = pax.plot([], [], lw=3)
        # 안테나(4×1 배열)를 위에서 본 모습: 빔과 수직인 막대 — 서보 장면에서 함께 회전
        self.body = [pax.plot([], [], c=FG, lw=7, solid_capstyle="round", clip_on=False)[0]
                     for _ in range(2)]
        self.pfill = None
        self.pax = pax

        qax = fig.add_axes([0.39, 0.30, 0.22, 0.36])
        qax.set(xlim=(-1.4, 9.0), ylim=(-2.6, 1.6), aspect="equal")
        qax.axis("off")
        qax.set_title("소자 4개의 급전 위상", fontsize=16)
        self.arrows, self.ptxt = [], []
        for i in range(4):
            cx = i * 2.5
            qax.add_patch(Circle((cx, 0), 1, fill=False, ec=LINE, lw=1.5))
            self.arrows.append(qax.add_patch(FancyArrowPatch((cx, 0), (cx + 1, 0), arrowstyle="-|>",
                                                            mutation_scale=18, lw=2.5)))
            qax.text(cx, -1.45, f"소자 {i + 1}", ha="center", fontsize=13, color=DIM)
            self.ptxt.append(qax.text(cx, -2.1, "", ha="center", fontsize=14))
        self.qcap = fig.text(0.50, 0.20, "", ha="center", fontsize=15, color=DIM, linespacing=1.5)

        hax = fig.add_axes([0.64, 0.12, 0.33, 0.62])
        self.im = hax.imshow(m.power_map("fixed", 0), origin="lower", extent=(*cfg.ROOM_X, *cfg.ROOM_Y),
                             vmin=-80, vmax=-40, cmap="viridis")
        self.htitle = room_axes(hax)

    def update(self, t):
        m = self.m
        if t < 9.0:                                    # 전자식: 2.25 s마다 포트 전환
            b = min(int(t / 2.25), 3)
            w = m.beams[b]
            g = m.system.gain("butler", self.az, b)
            pmap = m.power_map("butler", b)
            phases = np.degrees(np.angle(w / w[0]))
            color = COLOR["butler"]
            self.head.set_text(f"전자식 (버틀러 매트릭스) — 빔 {b + 1}: {m.beam_angles[b]:+.1f}°")
            self.sub.set_text("안테나는 고정, RF 스위치로 입력 포트만 바꿈 → 소자 사이 위상차가 바뀌어 빔이 꺾임 · 전환 수 µs")
            self.qcap.set_text(f"이웃 소자 위상차 {m.port_phase[b]:+.0f}°\n위상이 앞선 쪽의 반대 방향으로 빔이 향함")
        else:                                          # 기계식: 서보가 천천히 회전
            u = (t - 9.0) / 9.0
            ang = -55 + 110 * (0.5 - 0.5 * np.cos(np.pi * min(u, 1)))
            g = m.system.gain("servo", self.az, ang)
            pmap = m.power_map("servo", ang)
            phases = np.zeros(4)
            color = COLOR["servo"]
            self.head.set_text(f"기계식 (서보 모터) — 회전각 {ang:+.0f}°")
            self.sub.set_text(f"모든 소자를 같은 위상으로 급전하고 안테나 몸체를 돌림 · 회전 속도 약 {cfg.SERVO_SPEED_DPS:.0f}°/s")
            self.qcap.set_text("모든 소자 동위상 (0°)\n빔 방향 = 안테나가 바라보는 방향")
        body_ang = 0.0 if t < 9.0 else ang
        for side, ln in zip((-90, 90), self.body):
            ln.set_data([np.radians(body_ang + side)] * 2, [self.FLOOR, self.FLOOR + 3.5])
        th = np.radians(self.az)
        r = np.maximum(g, self.FLOOR)
        self.pline.set_data(th, r)
        self.pline.set_color(color)
        if self.pfill is not None:
            self.pfill.remove()
        self.pfill = self.pax.fill_between(th, self.FLOOR, r, color=color, alpha=0.25)
        for i, (arr, txt, ph) in enumerate(zip(self.arrows, self.ptxt, phases)):
            cx, rad = i * 2.5, np.radians(ph)
            arr.set_positions((cx, 0), (cx + np.cos(rad), np.sin(rad)))
            arr.set_color(color)
            txt.set_text(f"{(ph + 180) % 360 - 180:+.0f}°")
        self.im.set_data(pmap)
        self.htitle.set_text(f"방 안 수신 전력 · {TH:.0f} dBm 이상 면적 {np.mean(pmap >= TH):.0%}")


class LiveScene(Scene):
    title = "실시간 추적"
    PANELS = [("고정 빔", "fixed", "fixed"), ("서보 + RSSI", "servo", "servo"),
              ("버틀러 + RSSI", "butler", "butler"), ("버틀러 + 빔 스윕", "butler", "sweep")]

    def build(self, fig, m):
        self.m = m
        sc = m.new_scenario()
        self.res, self.sw = sc["res"], sc["sw"]
        self.T = self.res["t"][-1]
        self.duration = self.T / args.speed + 4.0
        self.info = fig.text(0.5, 0.865, "", ha="center", fontsize=21, weight="bold")
        fig.text(0.5, 0.83, "사람이 걸어다니면 → 위치(존)를 판별하고 → 빔이 따라갑니다.  "
                            "초록 점 = -60 dBm 이상 (양호), 빨간 점 = 음영", ha="center", fontsize=15, color=DIM)
        self.ims, self.users, self.trails, self.titles = [], [], [], []
        for i, (name, mode, key) in enumerate(self.PANELS):
            ax = fig.add_axes([0.025 + i * 0.245, 0.42, 0.225, 0.36])
            r = self.sw if key == "sweep" else self.res
            self.ims.append(ax.imshow(m.power_map(mode, self._state(mode, r, 0)), origin="lower",
                                      extent=(*cfg.ROOM_X, *cfg.ROOM_Y), vmin=-80, vmax=-40, cmap="viridis"))
            self.titles.append(room_axes(ax, name))
            self.titles[-1].set_color(COLOR[key])
            if key in ("servo", "butler"):
                ax.plot(*cfg.ANCHORS.T, "^", c="#f0b72f", ms=13, mec="k", clip_on=False, zorder=5)
            self.trails.append(ax.plot([], [], "w-", lw=1.2, alpha=0.5)[0])
            self.users.append(ax.plot([], [], "o", ms=16, mec="k", mew=2)[0])

        tax = fig.add_axes([0.05, 0.10, 0.56, 0.25])
        tax.axhline(TH, c=DIM, ls="--", lw=1)
        tax.set(xlim=(0, self.T), ylim=(-90, -30), xlabel="시간 [s]", ylabel="수신 전력 [dBm]")
        tax.grid(alpha=0.4)
        self.lines = [tax.plot([], [], c=COLOR[key], lw=2, label=name)[0]
                      for name, _, key in self.PANELS]
        tax.legend(loc="lower left", ncol=4, fontsize=12, facecolor=PANEL, edgecolor=LINE)

        bax = fig.add_axes([0.70, 0.10, 0.27, 0.25])
        bax.set(xlim=(0, 100), ylim=(-0.6, 3.6), yticks=[])
        bax.invert_yaxis()
        bax.set_title(f"{TH:.0f} dBm 이상 유지된 시간", fontsize=16)
        bax.set_xlabel("%")
        self.bars, self.btxt = [], []
        for i, (name, _, key) in enumerate(self.PANELS):
            self.bars.append(bax.add_patch(Rectangle((0, i - 0.35), 0, 0.7, color=COLOR[key])))
            bax.text(-2, i, name, ha="right", va="center", fontsize=13, color=COLOR[key])
            self.btxt.append(bax.text(1, i, "", va="center", fontsize=14, weight="bold"))
        bax.set_position([0.79, 0.10, 0.18, 0.25])

    @staticmethod
    def _state(mode, r, k):
        return {"fixed": 0, "servo": r["servo_angle"][k], "butler": r["butler_beam"][k]}[mode]

    def update(self, t):
        res, rx = self.res, self.m.last["rx"]
        k = min(int(t * args.speed / 0.005), len(res["t"]) - 1)
        x, y = res["pos"][k]
        for i, (name, mode, key) in enumerate(self.PANELS):
            r = self.sw if key == "sweep" else res
            if mode != "fixed":
                self.ims[i].set_data(self.m.power_map(mode, self._state(mode, r, k)))
            p = rx[key][k]
            self.users[i].set_data([x], [y])
            self.users[i].set_color(GOOD if p >= TH else BAD)
            self.trails[i].set_data(res["pos"][:k + 1:20, 0], res["pos"][:k + 1:20, 1])
            self.titles[i].set_text(f"{name}: {p:.0f} dBm")
            self.lines[i].set_data(res["t"][:k + 1:4], rx[key][:k + 1:4])
            ok = np.mean(rx[key][:k + 1] >= TH) * 100
            self.bars[i].set_width(ok)
            self.btxt[i].set_text(f"{ok:.0f}%")
            inside = ok > 70                            # 막대가 길면 막대 안쪽에 글자
            self.btxt[i].set(x=ok - 1.5 if inside else ok + 1.5, ha="right" if inside else "left",
                             color=BG if inside else FG)
        tz = res["true_zone"][k] + 1
        z = lambda r: (f"Z{r['est_zone'][k] + 1}" + ("" if r["est_zone"][k] + 1 == tz else " (오판정)"))
        self.info.set_text(f"#{self.m.run_no}회차   t = {res['t'][k]:4.1f} s   |   실제 존 Z{tz}   |   "
                           f"RSSI 판정 {z(res)}   |   빔 스윕 판정 {z(self.sw)}")


class ResultScene(Scene):
    title, duration = "결과", 18.0

    def build(self, fig, m):
        self.items = []
        a = lambda art, t0: self.items.append((art, t0)) or art
        fig.text(0.27, 0.86, "커버리지 비교 (사용자 방향으로 빔을 돌렸을 때)", ha="center", fontsize=21,
                 weight="bold")
        for i, mode in enumerate(st.MODES):
            ax = fig.add_axes([0.02 + i * 0.172, 0.47, 0.165, 0.33])
            ax.imshow(m.cov_maps[mode], origin="lower", extent=(*cfg.ROOM_X, *cfg.ROOM_Y),
                      vmin=-80, vmax=-40, cmap="viridis")
            ax.contour(m.xs, m.ys, m.cov_maps[mode], [TH], colors="w", linewidths=1.5)
            room_axes(ax, f"{st.MODE_LABEL[mode]}\n{TH:.0f} dBm 이상 {m.cov[mode]:.0%}").set_color(COLOR[mode])

        # 이번 회차 / 누적 평균: 신호 양호 시간
        bax = fig.add_axes([0.07, 0.09, 0.44, 0.27])
        keys = ["fixed", "servo", "butler", "sweep"]
        names = ["고정 빔", "서보+RSSI", "버틀러+RSSI", "버틀러+빔 스윕"]
        last = m.last["ok"] if m.last else {k: 0 for k in keys}
        avg = {k: np.mean([r[k] for r in m.runs]) if m.runs else 0 for k in keys}
        xpos = np.arange(4)
        bax.bar(xpos - 0.2, [last[k] * 100 for k in keys], 0.38, color=[COLOR[k] for k in keys])
        bax.bar(xpos + 0.2, [avg[k] * 100 for k in keys], 0.38, color=[COLOR[k] for k in keys], alpha=0.45)
        for x, k in zip(xpos, keys):
            bax.text(x - 0.2, last[k] * 100 + 2, f"{last[k]:.0%}", ha="center", fontsize=12)
        bax.set(xticks=xpos, xticklabels=names, ylim=(0, 115), ylabel="%")
        bax.set_title(f"걸어다니는 동안 {TH:.0f} dBm 이상 유지된 시간 — 진한 막대: 이번 회차, "
                      f"연한 막대: 누적 {len(m.runs)}회 평균", fontsize=14)
        bax.grid(axis="y", alpha=0.4)

        fig.text(0.76, 0.86, "목표(성공 기준) 대비 시뮬레이션 결과", ha="center", fontsize=21, weight="bold")
        rel = m.cov["butler"] / m.cov["fixed"] - 1
        rows = [
            ("패치 안테나 S11 < -10 dB", "< -40 dB" if m.s11 < -40 else f"{m.s11:.1f} dB", m.s11 < -10),
            ("4×1 배열 이득 ≥ 10 dBi", f"{m.array_gain:.1f} dBi", m.array_gain >= 10),
            ("커버 면적 25% 이상 개선", f"{m.cov['fixed']:.0%} → {m.cov['butler']:.0%} (+{rel:.0%})", rel >= 0.25),
            ("존 판별 ≥ 90% (RSSI 앵커)", f"평균 {m.zone_acc['rssi']:.0%}", m.zone_acc["rssi"] >= 0.9),
            ("존 판별 ≥ 90% (빔 스윕)",
             f"평균 {m.zone_acc['sweep']:.0%} (오판정 손실 {m.sweep_loss:.1f} dB)", m.zone_acc["sweep"] >= 0.9),
            ("빔 전환 ≤ 700 ms (서보)", f"최악 {m.servo_worst * 1e3:.0f} ms", m.servo_worst <= 0.7),
            ("빔 전환 ≤ 50 ms (전자식)", f"이번 회차 최대 {m.last['lat_max'] * 1e3:.0f} ms" if m.last else "-",
             bool(m.last) and m.last["lat_max"] <= 0.05),
        ]
        for i, (label, val, ok) in enumerate(rows):
            y = 0.76 - i * 0.088
            t0 = 0.8 + 0.7 * i
            a(fig.add_artist(FancyBboxPatch((0.555, y - 0.032), 0.425, 0.064, transform=fig.transFigure,
                                            boxstyle="round,pad=0.004", fc=PANEL, ec=LINE)), t0)
            a(fig.text(0.567, y, label, va="center", fontsize=16), t0)
            a(fig.text(0.79, y, val, va="center", fontsize=15, color=DIM), t0)
            a(fig.text(0.965, y, "통과" if ok else "미달", va="center", ha="right", fontsize=17,
                       weight="bold", color=GOOD if ok else BAD), t0)
        a(fig.text(0.767, 0.10, "빔 스윕은 정확도 90%에 조금 못 미치지만, 틀리는 곳이 빔 경계라\n"
                                "실제 신호 손실은 거의 없습니다 → 커버리지는 완벽 판별과 거의 같음",
                   ha="center", fontsize=15, color=COLOR["sweep"], linespacing=1.5), 6.0)

    def update(self, t):
        for art, t0 in self.items:
            art.set_alpha(fade(t, t0))


# ------------------------------------------------------------------ 관람객 체험
class Btn:
    """터치/클릭용 큰 버튼. matplotlib 위젯 대신 그림 좌표에 직접 그린다
    (장면을 다시 만들 때 콜백이 쌓이지 않고, 버튼마다 axes를 만들 때보다 프레임이 훨씬 빠름)."""

    def __init__(self, fig, rect, label, fn, color, fs=17):
        self.fig, self.rect, self.fn, self.color = fig, rect, fn, color
        x, y, w, h = rect
        fw, fh = fig.get_size_inches()
        self.box = fig.add_artist(FancyBboxPatch(
            (x + 0.001, y + 0.002), w - 0.002, h - 0.004, transform=fig.transFigure,
            mutation_aspect=fw / fh, boxstyle="round,pad=0,rounding_size=0.006", lw=2.5))  # 둥근 모서리 비율 보정
        self.txt = fig.text(x + w / 2, y + h / 2, label, ha="center", va="center", fontsize=fs)
        self.set(False)

    def hit(self, ev):
        x, y, w, h = self.rect
        fx, fy = ev.x / self.fig.bbox.width, ev.y / self.fig.bbox.height
        return x <= fx <= x + w and y <= fy <= y + h

    def set(self, on, enabled=True):
        self.box.set(fc=self.color if on else PANEL, ec=self.color if (on or enabled) else LINE)
        self.txt.set(color=BG if on else (FG if enabled else LINE), weight="bold" if on else "normal")


class SteerLoop:
    """관람객이 옮기는 사람을 10 Hz로 판별해 서보·버틀러 빔을 실시간으로 돌린다.
    규칙은 steering.simulate_closed_loop와 같다 (2회 연속 같은 판정 → 명령, 서보 데드타임·회전·안정화)."""

    def __init__(self, system, locator, pos):
        self.sys, self.loc = system, locator
        self.s, self.next_scan, self.preds = 0.0, 0.0, []
        self.zone = int(env.true_zone(*pos))
        self.servo = self.servo_target = system.zone_angles[self.zone]
        self.beam = self.zone
        self.pend_b = self.pend_s = self.servo_cmd = self.servo_arrive = None
        self.lat = {"servo": None, "butler": None}

    def set_locator(self, locator):
        self.loc, self.preds = locator, []

    def step(self, dt, pos):
        end = self.s + dt
        while self.s < end - 1e-12:
            h = min(0.005, end - self.s)
            self._sub(h, pos)
            self.s += h

    def _sub(self, h, pos):
        s = self.s
        if s >= self.next_scan:
            self.next_scan = s + cfg.SCAN_PERIOD_S
            self.preds = (self.preds + [int(self.loc.observe(*pos))])[-2:]
            if len(self.preds) == 2 and self.preds[0] == self.preds[1] != self.zone:
                self.zone = self.preds[1]
                t_cmd = s + self.loc.delay + cfg.HOST_LATENCY_S
                self.pend_b = (t_cmd + cfg.SWITCH_TIME_S, self.zone, s)
                self.pend_s = (t_cmd + cfg.SERVO_DEADTIME_S, self.sys.zone_angles[self.zone], s)
        if self.pend_b and s >= self.pend_b[0]:
            self.beam = self.pend_b[1]
            self.lat["butler"] = s - self.pend_b[2]
            self.pend_b = None
        if self.pend_s and s >= self.pend_s[0]:
            self.servo_target = float(np.clip(self.pend_s[1], -cfg.SERVO_LIMIT_DEG, cfg.SERVO_LIMIT_DEG))
            self.servo_cmd, self.servo_arrive, self.pend_s = self.pend_s[2], None, None
        step = cfg.SERVO_SPEED_DPS * h
        self.servo += float(np.clip(self.servo_target - self.servo, -step, step))
        if self.servo_cmd is not None and abs(self.servo - self.servo_target) < 1e-9:
            self.servo_arrive = s if self.servo_arrive is None else self.servo_arrive
            if s - self.servo_arrive >= cfg.SERVO_SETTLE_S:
                self.lat["servo"] = s - self.servo_cmd
                self.servo_cmd = None

    def busy(self, mode):
        if mode == "servo":
            return self.pend_s is not None or self.servo_cmd is not None
        return mode == "butler" and self.pend_b is not None


class TryScene(Scene):
    title, duration = "직접 해보기", float("inf")
    METHODS = [("fixed", "고정 빔"), ("servo", "서보 모터"), ("butler", "버틀러")]
    LOCS = [("rssi", "RSSI 앵커"), ("sweep", "빔 스윕")]
    ENVS = [(2.0, "넓은 홀"), (2.5, "사무실"), (3.2, "복잡한 실내")]
    ENV_DESC = {2.0: "트인 공간", 2.5: "책상·벽이 조금 있음", 3.2: "칸막이·사람이 많음"}
    RATES = [(1.0, "실제 속도"), (0.2, "1/5 느리게")]
    TX_MIN, TX_MAX, TX_STEP = -10, 20, 5
    START = (3.0, 6.5)
    NAMES = {"fixed": "고정 빔", "servo": "서보", "butler": "버틀러"}
    on_exit = None                                     # Exhibit이 지정 (자동 전시로 돌아가기)

    # ---- 화면 구성
    def build(self, fig, m):
        self.m = m
        if not hasattr(m, "try_G"):                    # 존 방향으로 빔을 돌렸을 때의 이득 지도, 환경별 경로손실
            base = env.received_power_dbm(m.X, m.Y, 0.0)
            m.try_G = {k: m.cov_maps[k] - base for k in st.MODES}
            d = np.hypot(m.X, m.Y)
            m.try_PL = {n: env.path_loss_db(d, n=n) for n, _ in self.ENVS}
        self.locs = {"rssi": env.RssiLocator(m.field, m.clf), "sweep": m.sweep}
        self._reset_state()
        self.touched, self.dragging, self.last_t, self.btns = False, False, None, []

        fig.text(0.5, 0.88, "직접 해보기 — 조건을 바꿔 가며 빔이 사람을 어떻게 따라가는지 확인해 보세요",
                 ha="center", fontsize=24, weight="bold")
        self.hint = fig.text(0.245, 0.835, "방 안 아무 곳이나 터치하면 사람이 그곳으로 이동합니다 (끌어서 움직여도 됩니다)",
                             ha="center", fontsize=15, color="#f0b72f")

        # 방 지도 (가로 0.44에 맞춰 방 비율 12 : 9.5 유지)
        h = 0.44 * 19.2 * (np.ptp(cfg.ROOM_Y) / np.ptp(cfg.ROOM_X)) / 10.8
        ax = self.map_ax = fig.add_axes([0.025, 0.12, 0.44, h])
        # 수신 전력 색 + 음영 어둡게를 한 장의 RGB로 직접 만들어 그림 (이미지 2장을 겹치면 프레임이 5배 느려짐)
        self.norm = plt.Normalize(-85, -35)
        self.lut = (plt.get_cmap("viridis")(np.linspace(0, 1, 256))[:, :3] * 255).astype(np.uint8)
        self.im = ax.imshow(np.zeros(m.X.shape + (3,), np.uint8), origin="lower",
                            extent=(*cfg.ROOM_X, *cfg.ROOM_Y))
        self.mtitle = room_axes(ax)
        for z, a in enumerate((-60, -15, 15, 60)):
            r = 6.4 if abs(a) > 30 else 8.9
            ax.text(r * np.sin(np.radians(a)), r * np.cos(np.radians(a)), f"Z{z + 1}", ha="center",
                    va="center", fontsize=15, weight="bold", zorder=4,
                    bbox=dict(fc=BG, ec=LINE, alpha=0.7, boxstyle="round,pad=0.25"))
        self.anchors, = ax.plot(*cfg.ANCHORS.T, "^", c="#f0b72f", ms=15, mec="k", clip_on=False, zorder=6)
        self.lobe = ax.add_patch(Polygon(np.zeros((3, 2)), closed=True, fc=(1, 1, 1, 0.13),
                                         ec=(1, 1, 1, 0.85), lw=2, zorder=3))
        self.person, = ax.plot([], [], "o", ms=24, mec="k", mew=2.5, zorder=7)
        cax = fig.add_axes([0.472, 0.12, 0.008, h])
        fig.colorbar(plt.cm.ScalarMappable(self.norm, "viridis"), cax=cax)
        cax.set_title("dBm", fontsize=12, color=DIM)

        # 조작 버튼
        x0, w, bh = 0.515, 0.245, 0.058

        def label(y, s):
            return fig.text(x0, y + bh + 0.012, s, fontsize=18, weight="bold")

        def row(y, items, fn, color):
            gap = 0.008
            bw = (w - gap * (len(items) - 1)) / len(items)
            out = {}
            for i, (k, s) in enumerate(items):
                out[k] = Btn(fig, [x0 + i * (bw + gap), y, bw, bh], s, lambda k=k: fn(k), color)
                self.btns.append(out[k])
            return out

        label(0.715, "① 빔 방식")
        self.b_method = row(0.715, self.METHODS, self.set_method, COLOR["servo"])
        self.l_loc = label(0.595, "")
        self.b_loc = row(0.595, self.LOCS, self.set_loc, COLOR["sweep"])
        label(0.475, "③ 송신 전력")
        self.b_tx = row(0.475, [(-1, "-"), (0, ""), (1, "+")], self.step_tx, "#f0b72f")
        self.btns.remove(self.b_tx[0])                 # 가운데 칸은 값 표시용
        self.b_tx[0].txt.set(fontsize=22, weight="bold")
        for k in (-1, 1):
            self.b_tx[k].txt.set_fontsize(28)
        label(0.355, "④ 실내 환경")
        self.b_env = row(0.355, self.ENVS, self.set_env, GOOD)
        self.env_desc = fig.text(x0, 0.338, "", fontsize=13, color=DIM, va="top")
        label(0.205, "⑤ 재생 속도")
        self.b_rate = row(0.205, self.RATES, self.set_rate, DIM)
        gap = 0.008
        bw = (w - gap) / 2
        self.btns.append(Btn(fig, [x0, 0.12, bw, bh], "처음 설정으로", self.reset, LINE, fs=15))
        self.btns.append(Btn(fig, [x0 + bw + gap, 0.12, bw, bh], "자동 전시로 돌아가기",
                             lambda: self.on_exit and self.on_exit(), LINE, fs=15))

        # 현재 위치 상태판
        fig.add_artist(FancyBboxPatch((0.785, 0.465), 0.2, 0.335, transform=fig.transFigure,
                                      boxstyle="round,pad=0.004", fc=PANEL, ec=LINE))
        cx = 0.885
        fig.text(cx, 0.772, "사람이 있는 곳의 수신 전력", ha="center", fontsize=16, color=DIM)
        self.r_power = fig.text(cx, 0.705, "", ha="center", va="center", fontsize=44, weight="bold")
        self.r_state = fig.text(cx, 0.645, "", ha="center", va="center", fontsize=19, weight="bold")
        self.r_zone = fig.text(cx, 0.595, "", ha="center", va="center", fontsize=15)
        fig.text(cx, 0.553, "같은 자리, 다른 방식이었다면", ha="center", va="center", fontsize=13, color=DIM)
        self.r_cmp = {k: fig.text(cx + (i - 1) * 0.066, 0.522, "", ha="center", va="center", fontsize=14,
                                  color=COLOR[k]) for i, k in enumerate(st.MODES)}
        self.r_lat = fig.text(cx, 0.486, "", ha="center", va="center", fontsize=14, color=DIM)

        # 방 전체 커버 면적 (빔을 존 방향으로 돌렸을 때)
        bax = fig.add_axes([0.845, 0.12, 0.13, 0.25])
        bax.set(xlim=(0, 100), ylim=(-0.6, 2.6), yticks=[], xticks=[0, 50, 100])
        bax.invert_yaxis()
        bax.set_title(f"방 전체 중 {TH:.0f} dBm 이상 면적", fontsize=15)
        self.cbars, self.ctxt = {}, {}
        for i, k in enumerate(st.MODES):
            self.cbars[k] = bax.add_patch(Rectangle((0, i - 0.35), 0, 0.7, color=COLOR[k]))
            bax.text(-3, i, self.NAMES[k], ha="right", va="center", fontsize=14, color=COLOR[k])
            self.ctxt[k] = bax.text(0, i, "", va="center", fontsize=14, weight="bold")
        # 매 프레임 바뀌는 것만 다시 그린다 (나머지는 배경으로 캐시 → 버튼을 누를 때만 전체 다시 그림)
        #   지도 위에 얹힌 것(존 경계선·라벨·앵커·빔·사람)은 이미지보다 위에 다시 그려야 하므로 함께 넣음
        over = sorted(ax.lines + ax.texts + ax.patches, key=lambda a: a.get_zorder())
        self.dynamic = [self.im, *over, *ax.spines.values(), self.r_power, self.r_state, self.r_zone,
                        *self.r_cmp.values(), self.r_lat, self.hint]
        self.map_region = (0.02, 0.11, 0.45, h + 0.02)     # 방 지도 (+ 가장자리 앵커)
        self._sync()

    @property
    def blit_regions(self):
        regions = [self.map_region, (0.785, 0.465, 0.2, 0.335)]   # 지도, 상태판
        if not self.touched:
            regions.append((0.02, 0.82, 0.46, 0.045))       # 깜빡이는 안내 문구 (처음 터치 전까지만)
        return regions

    def _reset_state(self):
        self.method, self.loc_key, self.tx, self.n, self.rate = "butler", "rssi", cfg.TX_POWER_DBM, cfg.PL_EXP, 1.0
        self.pos = np.array(self.START, float)
        self.locs["rssi"].buf = []
        self.loop = SteerLoop(self.m.system, self.locs[self.loc_key], self.pos)
        self.tz, self.t_enter = int(env.true_zone(*self.pos)), 0.0

    # ---- 조작
    def set_method(self, k):
        self.method = k
        self._sync()

    def set_loc(self, k):
        self.loc_key = k
        self.locs["rssi"].buf = []
        self.loop.set_locator(self.locs[k])
        self._sync()

    def step_tx(self, d):
        self.tx = float(np.clip(self.tx + d * self.TX_STEP, self.TX_MIN, self.TX_MAX))
        self._sync()

    def set_env(self, n):
        self.n = n
        self._sync()

    def set_rate(self, r):
        self.rate = r
        self._sync()

    def reset(self):
        self._reset_state()
        self._sync()

    def move(self, x, y):
        self.pos = np.clip([x, y], [cfg.ROOM_X[0] + 0.2, cfg.ROOM_Y[0] + 0.3],
                           [cfg.ROOM_X[1] - 0.2, cfg.ROOM_Y[1] - 0.2])
        if not self.touched:                            # 안내 문구를 흐리게 바꾼 화면을 한 번 전체로 다시 그림
            self.touched = self.dirty = True

    def press(self, ev):
        for b in self.btns:
            if b.hit(ev):
                b.fn()
                return
        if self.map_ax.contains_point((ev.x, ev.y)):
            self.dragging = True
            self.move(*self.map_ax.transData.inverted().transform((ev.x, ev.y)))

    def drag(self, ev):
        if self.dragging and self.map_ax.contains_point((ev.x, ev.y)):
            self.move(*self.map_ax.transData.inverted().transform((ev.x, ev.y)))

    def release(self, ev):
        self.dragging = False

    # ---- 그리기
    def _sync(self):
        """설정이 바뀌었을 때만 다시 그리는 부분 (버튼 상태, 커버 면적 막대)."""
        self.dirty = True
        self.mtitle.set_text(f"{self.NAMES[self.method]} · 수신 전력 지도 (어둡게 가린 곳 = {TH:.0f} dBm 미만 음영)")
        self.mtitle.set_color(COLOR[self.method])
        for k, b in self.b_method.items():
            b.set(k == self.method)
        fixed = self.method == "fixed"
        for k, b in self.b_loc.items():
            b.set(k == self.loc_key and not fixed, enabled=not fixed)
        self.l_loc.set_text("② 위치 판별" + (" — 고정 빔은 사용 안 함" if fixed else ""))
        for k in (-1, 1):
            self.b_tx[k].set(False, enabled=self.TX_MIN <= self.tx + k * self.TX_STEP <= self.TX_MAX)
        self.b_tx[0].txt.set_text(f"{self.tx:+.0f} dBm")
        self.b_tx[0].set(False)
        for n, b in self.b_env.items():
            b.set(n == self.n)
        self.env_desc.set_text(f"{self.ENV_DESC[self.n]} · 거리가 2배가 되면 신호 {10 * self.n * np.log10(2):.1f} dB 감소")
        for r, b in self.b_rate.items():
            b.set(r == self.rate)
        self.anchors.set_visible(self.loc_key == "rssi" and not fixed)
        base = self.tx + cfg.RX_GAIN_DBI - self.m.try_PL[self.n]
        for k in st.MODES:
            ok = np.mean(base + self.m.try_G[k] >= TH) * 100
            self.cbars[k].set_width(ok)
            self.cbars[k].set_alpha(1.0 if k == self.method else 0.4)
            inside = ok > 60
            self.ctxt[k].set(text=f"{ok:.0f}%", x=ok - 2 if inside else ok + 2, ha="right" if inside else "left",
                             color=BG if inside else FG)

    def _state(self, mode):
        return {"fixed": 0, "servo": self.loop.servo, "butler": self.loop.beam}[mode]

    def _power(self, mode, x, y, state):
        return (self.tx + self.m.system.gain(mode, env.azimuth_deg(x, y), state) + cfg.RX_GAIN_DBI
                - env.path_loss_db(np.hypot(x, y), n=self.n))

    def update(self, t):
        m, mode = self.m, self.method
        dt = 0.0 if self.last_t is None else float(np.clip(t - self.last_t, 0, 0.2))
        self.last_t = t
        self.loop.step(dt * self.rate, self.pos)
        x, y = self.pos
        tz = int(env.true_zone(x, y))
        if tz != self.tz:
            self.tz, self.t_enter = tz, self.loop.s

        state = self._state(mode)
        P = self.tx + m.system.gain(mode, m.AZ, state) + cfg.RX_GAIN_DBI - m.try_PL[self.n]
        rgb = self.lut[(np.clip(self.norm(P), 0, 1) * 255).astype(int)]
        rgb[P < TH] //= 3                                # 음영지역은 어둡게
        self.im.set_data(rgb)

        az = np.arange(-90, 90.5, 1.0)                 # 빔 모양 (방 지도 위에 겹쳐 그림)
        g = m.system.gain(mode, az, state)
        r = 5.5 * np.clip((g + 10) / 23, 0, 1)
        self.lobe.set_xy(np.c_[r * np.sin(np.radians(az)), cfg.ROOM_Y[0] + r * np.cos(np.radians(az))])

        # 내림 표시: -60.3 dBm이 "-60 dBm 음영"으로 보이지 않도록 (표시값 >= -60 ⇔ 양호)
        p = {k: float(np.floor(self._power(k, x, y, self._state(k)))) for k in st.MODES}
        good = p[mode] >= TH
        self.person.set_data([x], [y])
        self.person.set_color(GOOD if good else BAD)
        self.r_power.set(text=f"{p[mode]:.0f} dBm", color=GOOD if good else BAD)
        self.r_state.set(text="양호 — 통신 잘 됨" if good else "음영 — 신호 부족", color=GOOD if good else BAD)
        for k, txt in self.r_cmp.items():
            txt.set(text=f"{self.NAMES[k]} {p[k]:.0f}", weight="bold" if k == mode else "normal")

        ez = self.loop.zone
        if mode == "fixed":
            self.r_zone.set(text=f"실제 존 Z{tz + 1} · 고정 빔은 늘 정면만 비춤", color=DIM)
        elif ez == tz:
            self.r_zone.set(text=f"실제 존 Z{tz + 1} · 판정 Z{ez + 1} (일치)", color=GOOD)
        elif self.loop.s - self.t_enter < 0.8:           # RSSI 이동평균 + 2회 연속 판정에 걸리는 시간
            self.r_zone.set(text=f"실제 존 Z{tz + 1} · 판정하는 중...", color=FG)
        else:
            self.r_zone.set(text=f"실제 존 Z{tz + 1} · 판정 Z{ez + 1} (오판정)", color=BAD)
        if mode == "fixed":
            self.r_lat.set_text("빔 전환 없음")
        elif self.loop.busy(mode):
            self.r_lat.set_text("서보 모터 회전 중..." if mode == "servo" else "빔 전환 중...")
        elif self.loop.lat[mode] is not None:
            self.r_lat.set_text(f"마지막 빔 전환: 판정 후 {self.loop.lat[mode] * 1e3:.0f} ms")
        else:
            self.r_lat.set_text("사람을 다른 존으로 옮겨 보세요")
        self.hint.set_alpha(0.35 if self.touched else 0.6 + 0.4 * np.sin(2 * np.pi * t / 1.6))

# ------------------------------------------------------------------ 진행기
class Exhibit:
    def __init__(self, model):
        self.m = model
        self.scenes = [IntroScene(), BeamScene(), LiveScene(), ResultScene()]
        self.try_scene = TryScene()
        self.try_scene.on_exit = lambda: self.show(0)
        self.fig = plt.figure(figsize=(19.2, 10.8), dpi=100)
        self.idx, self.paused, self.paused_at, self.trying = 0, False, 0.0, False
        self.last_input = time.perf_counter()
        self.show(0)

    def chrome(self):
        f = self.fig
        f.text(0.015, 0.965, "빔포밍 커버리지 최적화 시뮬레이션", fontsize=16, color=DIM, va="center")
        items = self.scenes + ([] if args.no_interact else [self.try_scene])
        cur = len(self.scenes) if self.trying else self.idx
        for i, s in enumerate(items):
            on = i == cur
            f.text(0.52 + i * 0.095, 0.965, ("● " if on else "○ ") + s.title, fontsize=15, va="center",
                   color=FG if on else DIM, weight="bold" if on else "normal")
        keys = "Space 일시정지 · ←/→ 장면 이동 · " + ("" if args.no_interact else "T 체험 · ") + "Esc 종료"
        f.text(0.985, 0.025, keys, ha="right", fontsize=11, color=LINE)
        self.cta = None
        if not self.trying and not args.no_interact:      # 자동 반복 중: 관람객 참여 유도 문구
            self.cta = f.text(0.5, 0.022, "화면을 터치하면 직접 조작해 볼 수 있습니다", ha="center", va="center",
                              fontsize=18, weight="bold", color="#f0b72f", zorder=50,
                              bbox=dict(fc=BG, ec="#f0b72f", boxstyle="round,pad=0.35"))
        self.idle_txt = f.text(0.5, 0.045, "", ha="center", va="center", fontsize=17, color=BG, zorder=50,
                               bbox=dict(fc="#f0b72f", ec="none", boxstyle="round,pad=0.4"))
        self.idle_txt.set_visible(False)
        bar = f.add_axes([0, 0, 1, 0.006])
        bar.set(xlim=(0, 1), ylim=(0, 1))
        bar.axis("off")
        self.progress = bar.add_patch(Rectangle((0, 0), 0, 1, color="#f0b72f" if self.trying else COLOR["servo"]))
        self.pause_txt = f.text(0.5, 0.5, "", ha="center", va="center", fontsize=40, weight="bold",
                                bbox=dict(fc=PANEL, ec=LINE, boxstyle="round,pad=0.6"), zorder=100)
        self.pause_txt.set_visible(False)

    def _build(self, scene):
        self.bg, self.idle_was_visible = None, False
        self.fig.clf()
        self.scene = scene
        self.chrome()
        scene.build(self.fig, self.m)
        self.start = time.perf_counter()
        self.set_cursor("arrow" if self.trying else "none")

    def show(self, idx):
        self.trying, self.paused = False, False
        self.idx = idx % len(self.scenes)
        self._build(self.scenes[self.idx])

    def enter_try(self):
        self.trying, self.paused = True, False
        self.last_input = time.perf_counter()
        self._build(self.try_scene)

    def set_cursor(self, name):
        """전체화면 자동 반복 중에는 커서를 숨기고, 체험 모드에서는 보여 준다."""
        if args.windowed or args.snapshot:
            return
        try:
            self.fig.canvas.get_tk_widget().config(cursor=name)
        except Exception:
            pass

    def tick(self, _=None):
        if self.paused:
            return []
        now = time.perf_counter()
        t = now - self.start
        if self.trying:
            left = args.idle - (now - self.last_input)
            if left <= 0:                                  # 조작이 끊기면 자동 반복으로 복귀
                self.show(0)
                t = 0.0
            else:
                self.idle_txt.set_text(f"{left:.0f}초 뒤 자동 전시로 돌아갑니다 — 계속하려면 화면을 터치하세요")
                self.idle_txt.set_visible(left <= 15)
                self.progress.set_width(left / args.idle)
        elif t >= self.scene.duration:
            self.show(self.idx + 1)
            t = 0.0
        self.scene.update(t)
        if not self.trying:
            self.progress.set_width(min(t / self.scene.duration, 1))
            if self.cta is not None:
                self.cta.set_alpha(0.55 + 0.45 * np.cos(2 * np.pi * (now % 2.0) / 2.0))
        return []

    def frame(self):
        """타이머가 40 ms마다 호출. 체험 장면은 바뀌는 부분만 다시 그려(blit) 터치 반응을 빠르게 한다."""
        if self.paused:
            return
        t_frame = time.perf_counter()
        self.tick()
        c = self.fig.canvas
        if not self.trying:
            c.draw_idle()
            return
        self._draw_try(c)
        if hasattr(self, "timer"):   # Tk 타이머는 콜백이 끝난 뒤 다시 걸리므로, 그린 시간만큼 간격을 줄여 ~25 fps 목표
            self.timer.interval = int(max(5, 40 - (time.perf_counter() - t_frame) * 1e3))

    def _draw_try(self, c):
        dyn = self.scene.dynamic + [self.progress, self.idle_txt]
        size = c.get_width_height()
        full = self.bg is None or self.scene.dirty or size != self.bg_size
        if full:
            vis = [a.get_visible() for a in dyn]
            for a in dyn:
                a.set_visible(False)
            c.draw()                                        # 정적인 배경만 그려서 저장
            self.bg, self.bg_size, self.scene.dirty = c.copy_from_bbox(self.fig.bbox), size, False
            for a, v in zip(dyn, vis):
                a.set_visible(v)
        c.restore_region(self.bg)
        for a in dyn:
            if a.get_visible():
                self.fig.draw_artist(a)
        if full:
            c.blit(self.fig.bbox)
        else:                                               # 화면 전체 대신 바뀌는 영역만 화면에 복사
            regions = self.scene.blit_regions + [(0, 0, 1, 0.007)]          # + 진행 막대
            idle_vis = self.idle_txt.get_visible()
            if idle_vis or self.idle_was_visible:
                regions.append((0.25, 0.015, 0.5, 0.06))                    # 카운트다운 문구
            self.idle_was_visible = idle_vis
            for r in regions:
                c.blit(Bbox.from_bounds(*r).transformed(self.fig.transFigure))

    # ---- 관람객 입력 (터치스크린은 마우스 클릭으로 들어옴)
    def on_press(self, ev):
        if args.no_interact:
            return
        self.last_input = time.perf_counter()
        if not self.trying:
            self.enter_try()                               # 첫 터치는 체험 모드로 들어가기만 함
            return
        if self.paused:
            self.toggle_pause()
        self.scene.press(ev)

    def on_motion(self, ev):
        if self.trying and self.scene.dragging:
            self.last_input = time.perf_counter()
            self.scene.drag(ev)

    def on_release(self, ev):
        if self.trying:
            self.scene.release(ev)

    def toggle_pause(self):
        self.paused = not self.paused
        if self.paused:
            self.paused_at = time.perf_counter()
        else:
            self.start += time.perf_counter() - self.paused_at
            self.last_input = time.perf_counter()
        self.pause_txt.set_text("일시정지" if self.paused else "")
        self.pause_txt.set_visible(self.paused)
        self.fig.canvas.draw_idle()

    def on_key(self, ev):
        if ev.key in ("escape", "q"):
            plt.close(self.fig)
        elif ev.key == " ":
            self.toggle_pause()
        elif ev.key in ("t", "i") and not args.no_interact:
            self.show(0) if self.trying else self.enter_try()
        elif ev.key in ("right", "n"):
            self.show(0 if self.trying else self.idx + 1)
        elif ev.key in ("left", "p"):
            self.show(-1 if self.trying else self.idx - 1)

    def run(self):
        c = self.fig.canvas
        c.mpl_connect("key_press_event", self.on_key)
        c.mpl_connect("button_press_event", self.on_press)
        c.mpl_connect("motion_notify_event", self.on_motion)
        c.mpl_connect("button_release_event", self.on_release)
        mgr = self.fig.canvas.manager
        if not args.windowed:
            try:
                mgr.full_screen_toggle()
            except Exception:
                pass
            self.set_cursor("none")
        try:
            mgr.set_window_title("빔포밍 시뮬레이션 전시")
        except Exception:
            pass
        self.timer = c.new_timer(interval=40)
        self.timer.add_callback(self.frame)
        self.timer.start()
        plt.show()

    def snapshot(self, out):
        os.makedirs(out, exist_ok=True)
        plan = {0: [12.5], 1: [3.0, 13.0], 2: [6.0, None], 3: [17.0]}
        for i, times in plan.items():
            self.show(i)
            for j, t in enumerate(times):
                t = self.scene.duration - 0.1 if t is None else t
                self.scene.update(t)
                self.progress.set_width(t / self.scene.duration)
                name = os.path.join(out, f"scene{i + 1}_{j + 1}.png")
                self.fig.savefig(name)
                print("저장:", name)
        if args.no_interact:
            return
        # 체험 장면: 관람객 조작을 흉내 내서 저장
        self.enter_try()
        s = self.try_scene

        def run_for(sec, t0):
            for k in range(int(sec / 0.04)):
                s.update(t0 + k * 0.04)
            return t0 + sec

        t = run_for(1.0, 0.0)
        s.move(4.5, 4.0)                                   # 버틀러 + RSSI, 오른쪽 아래 존으로 이동
        t = run_for(1.5, t)
        self.fig.savefig(name := os.path.join(out, "scene5_1.png"))
        print("저장:", name)
        s.set_method("servo")                              # 서보, 1/5 느리게, 복잡한 실내, 송신 +10 dBm
        s.set_rate(0.2)
        s.set_env(3.2)
        s.step_tx(1)
        t = run_for(2.0, t)
        s.move(-4.0, 3.0)                                  # 반대편으로 이동 → 서보가 도는 도중을 캡처
        while not (s.loop.busy("servo") and s.loop.servo < 10) and t < 30:
            t = run_for(0.04, t)
        self.fig.savefig(name := os.path.join(out, "scene5_2.png"))
        print("저장:", name)


if __name__ == "__main__":
    ex = Exhibit(Model())
    if args.snapshot:
        ex.snapshot(args.snapshot)
    else:
        ex.run()
    sys.exit(0)
