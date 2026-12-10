"""폐루프 라이브 데모 애니메이션 (시연/백업 영상 대체).

    python demo.py                 # 창으로 재생
    python demo.py --save demo.gif # GIF로 저장 (results/ 아래)
"""
import argparse
import os

import matplotlib
import numpy as np

import config as cfg
import environment as env
import steering as st

ap = argparse.ArgumentParser()
ap.add_argument("--save", help="GIF 파일 이름 (예: demo.gif)")
ap.add_argument("--speed", type=float, default=2.0, help="재생 배속")
args = ap.parse_args()
if args.save:
    matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation, PillowWriter

plt.rcParams.update({"font.family": "Malgun Gothic", "axes.unicode_minus": False})

rng = np.random.default_rng(cfg.RNG_SEED)
system = st.BeamSystem()
field = env.RssiField(rng)
clf = env.ZoneClassifier().fit(field, rng)
print("폐루프 시뮬레이션 계산 중...")
res = st.simulate_closed_loop(system, env.RssiLocator(field, clf))
sw = st.simulate_closed_loop(system, st.BeamSweep(system, rng))

# (패널 이름, 빔 방식, 시뮬레이션 결과, 색)
PANELS = [("고정 빔", "fixed", res, st.MODE_COLOR["fixed"]),
          ("서보 + RSSI", "servo", res, st.MODE_COLOR["servo"]),
          ("버틀러 + RSSI", "butler", res, st.MODE_COLOR["butler"]),
          ("버틀러 + 빔 스윕", "butler", sw, "#9467bd")]

xs, ys, X, Y = env.room_grid(0.2)
AZ = env.azimuth_deg(X, Y)


def power_map(mode, state):
    return env.received_power_dbm(X, Y, system.gain(mode, AZ, state))


def beam_state(mode, r, k):
    return {"fixed": 0, "servo": r["servo_angle"][k], "butler": r["butler_beam"][k]}[mode]


fps = 20
step = int(round(1 / fps * args.speed / 0.005))
frames = range(0, len(res["t"]), step)

fig = plt.figure(figsize=(17, 8.5))
gs = fig.add_gridspec(2, 4, height_ratios=[1.6, 1], hspace=0.25, wspace=0.08,
                      left=0.04, right=0.92, top=0.9, bottom=0.07)
axes = [fig.add_subplot(gs[0, i]) for i in range(4)]
ax_t = fig.add_subplot(gs[1, :])
ims, users, trails, titles, lines = [], [], [], [], []
for ax, (name, mode, r, color) in zip(axes, PANELS):
    ims.append(ax.imshow(power_map(mode, beam_state(mode, r, 0)), origin="lower",
                         extent=(*cfg.ROOM_X, *cfg.ROOM_Y), vmin=-80, vmax=-40, cmap="viridis"))
    for e in cfg.ZONE_EDGES_DEG[1:-1]:
        ax.plot([0, 12 * np.sin(np.radians(e))], [0, 12 * np.cos(np.radians(e))], "w:", lw=0.8)
    if r is res and mode != "fixed":
        ax.plot(*cfg.ANCHORS.T, "r^", ms=9)          # RSSI 방식만 앵커 사용
    ax.plot(0, cfg.ROOM_Y[0], "ws", ms=9, mec="k")
    trails.append(ax.plot([], [], "w-", lw=1, alpha=0.6)[0])
    users.append(ax.plot([], [], "o", ms=12, mec="k", mew=1.5)[0])
    titles.append(ax.set_title(name, fontsize=11))
    ax.set(xlim=cfg.ROOM_X, ylim=cfg.ROOM_Y, xticks=[], yticks=[])
    lines.append(ax_t.plot([], [], c=color, lw=1.5, label=name)[0])
fig.colorbar(ims[-1], cax=fig.add_axes([0.935, 0.42, 0.01, 0.48]), label="수신 전력 [dBm]")
ax_t.axhline(cfg.COVERAGE_TH_DBM, c="k", ls="--", lw=0.8)
ax_t.set(xlim=(0, res["t"][-1]), ylim=(-90, -30), xlabel="시간 [s]", ylabel="사용자 수신 전력 [dBm]")
ax_t.legend(loc="lower left", ncol=4)
ax_t.grid(alpha=0.3)
info = fig.suptitle("")


def update(k):
    t, (x, y) = res["t"][k], res["pos"][k]
    for i, (name, mode, r, _) in enumerate(PANELS):
        if mode != "fixed":
            ims[i].set_data(power_map(mode, beam_state(mode, r, k)))
        p = r["rx"][mode][k]
        users[i].set_data([x], [y])
        users[i].set_color("lime" if p >= cfg.COVERAGE_TH_DBM else "red")
        trails[i].set_data(res["pos"][:k + 1, 0], res["pos"][:k + 1, 1])
        lines[i].set_data(res["t"][:k + 1], r["rx"][mode][:k + 1])
        titles[i].set_text(f"{name}: {p:.1f} dBm")
    tz = res["true_zone"][k] + 1
    mark = lambda r: f"Z{r['est_zone'][k] + 1}{'' if r['est_zone'][k] + 1 == tz else ' (오판정)'}"
    info.set_text(f"t = {t:5.1f} s   |   실제 존 Z{tz}   |   RSSI 판정 {mark(res)}   |   "
                  f"빔 스윕 판정 {mark(sw)}")
    return []


anim = FuncAnimation(fig, update, frames=frames, interval=1000 / fps, blit=False, repeat=False)
if args.save:
    out = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results", args.save)
    print("저장 중:", out)
    anim.save(out, writer=PillowWriter(fps=fps), dpi=70)
else:
    plt.show()
