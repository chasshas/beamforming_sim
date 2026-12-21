"""빔 지향 방식 3종(고정 / 기계식 서보 / 전자식 버틀러)과 폐루프 시간 시뮬레이션."""
import numpy as np

import antenna as ant
import config as cfg
import environment as env

MODES = ["fixed", "servo", "butler"]
MODE_LABEL = {"fixed": "고정 빔", "servo": "기계식 (서보)", "butler": "전자식 (버틀러)"}
MODE_COLOR = {"fixed": "#888888", "servo": "#1f77b4", "butler": "#d62728"}


class BeamSystem:
    """방식별 수평면 이득 테이블. 서보는 배열 전체를 회전, 버틀러는 4개 고정 빔 중 선택."""

    def __init__(self, substrate=cfg.FINAL_SUBSTRATE):
        self.design = ant.design_patch(cfg.SUBSTRATES[substrate])
        eff = self.design["efficiency"]
        self.az = np.arange(-180, 180.01, 0.1)
        self.g_broadside = ant.gain_pattern_dbi(ant.steering_weights(0), self.az, eff,
                                                cfg.SPLITTER_LOSS_DB)
        beams, self.beam_angles, self.port_phase = ant.butler_beams()
        self.g_butler = [ant.gain_pattern_dbi(w, self.az, eff, cfg.BUTLER_LOSS_DB) for w in beams]
        self.zone_angles = self.beam_angles            # 서보도 같은 4방향을 지향 (좌표 추정 없음)

    def _interp(self, table, az):
        return np.interp((np.asarray(az) + 180) % 360 - 180, self.az, table)

    def gain(self, mode, az, state):
        """state: 서보=현재 회전각[deg], 버틀러=선택 빔 index, 고정=무시."""
        if mode == "fixed":
            return self._interp(self.g_broadside, az)
        if mode == "servo":
            return self._interp(self.g_broadside, np.asarray(az) - state)
        return self._interp(self.g_butler[int(state)], az)

    def state_for_zone(self, mode, zone):
        return {"fixed": 0, "servo": self.zone_angles[zone], "butler": zone}[mode]

    def coverage_map(self, mode, X, Y, zone_map=None, channel=None):
        """각 위치에서 (해당 존으로 빔을 돌렸을 때) 수신 전력 [dBm].
        zone_map: 위치별로 고른 존/빔 (기본: 기하학적 존). channel: env.LinkChannel (없으면 섀도잉 없음)."""
        az = env.azimuth_deg(X, Y)
        zones = env.true_zone(X, Y) if zone_map is None else zone_map
        g = np.zeros(np.shape(X))
        for z in range(4):
            m = zones == z
            g[m] = self.gain(mode, az[m], self.state_for_zone(mode, z))
        shadow = 0.0
        if channel is not None:
            shadow = channel.shadow_at(X, Y)
            if mode == "butler" and cfg.BEAM_DEV_IS_REAL:
                shadow = shadow + np.take_along_axis(channel.beam_dev_at(X, Y),
                                                     np.asarray(zones)[..., None], -1)[..., 0]
        return env.received_power_dbm(X, Y, g, shadow_db=shadow)

    def candidate_powers(self, mode, x, y, channel=None):
        """서보(4방향) 또는 버틀러(4빔) 후보별 실제 수신 전력 [dBm], shape (..., 4)."""
        x, y = np.asarray(x, float), np.asarray(y, float)
        az = env.azimuth_deg(x, y)
        g = np.stack([self.gain(mode, az, self.state_for_zone(mode, b)) for b in range(4)], -1)
        p = env.received_power_dbm(x[..., None], y[..., None], g)
        if channel is not None:
            p = p + channel.shadow_at(x, y)[..., None]
            if mode == "butler" and cfg.BEAM_DEV_IS_REAL:
                p = p + channel.beam_dev_at(x, y)
        return p

    def oracle(self, mode, x, y, channel=None):
        """오라클: 4개 후보 중 실제 수신 전력이 가장 큰 빔/방향. (index, 전력[dBm])"""
        p = self.candidate_powers(mode, x, y, channel)
        return p.argmax(-1), p.max(-1)


# ---------------- 폐루프 시뮬레이션 ----------------
DEFAULT_PATH = np.array([[-4.5, 2.0], [-1.0, 6.0], [3.0, 3.0], [5.0, 8.5],
                         [0.0, 9.0], [-5.0, 7.0], [-2.0, 1.5], [4.5, 1.5]])


def walk(path=DEFAULT_PATH, speed=1.0, dt=0.005):
    seg = np.diff(path, axis=0)
    seg_len = np.hypot(*seg.T)
    cum = np.concatenate([[0], np.cumsum(seg_len)])
    t = np.arange(0, cum[-1] / speed, dt)
    s = t * speed
    i = np.clip(np.searchsorted(cum, s, side="right") - 1, 0, len(seg) - 1)
    frac = ((s - cum[i]) / seg_len[i])[:, None]
    return t, path[i] + frac * seg[i]


def random_path(rng, n=7, min_step=3.0):
    """방 안 무작위 이동 경로 (연속 지점 간 최소 min_step m). 전시 모드와 같은 규칙."""
    lo, hi = [cfg.ROOM_X[0] + 1, cfg.ROOM_Y[0] + 0.7], [cfg.ROOM_X[1] - 1, cfg.ROOM_Y[1] - 0.7]
    pts = [rng.uniform(lo, hi)]
    while len(pts) < n:
        p = rng.uniform(lo, hi)
        if np.hypot(*(p - pts[-1])) > min_step:
            pts.append(p)
    return np.array(pts)


def simulate_closed_loop(system, locator, path=DEFAULT_PATH, speed=1.0, dt=0.005, channel=None):
    """locator: env.RssiLocator(방식 A) 또는 BeamSweep(방식 B). observe(x, y) → 존 추정.
    channel: env.LinkChannel이면 수신 전력에 섀도잉(버틀러는 빔별 편차 포함)을 더하고,
    서보·버틀러 각각의 오라클(그 순간 가장 센 후보) 전력도 함께 돌려준다."""
    t, pos = walk(path, speed, dt)
    az = env.azimuth_deg(pos[:, 0], pos[:, 1])
    tz = env.true_zone(pos[:, 0], pos[:, 1])

    scan_every = int(round(cfg.SCAN_PERIOD_S / dt))
    preds = []
    zone = tz[0]                                       # 시작 시 올바른 존으로 초기화
    servo_angle = servo_target = system.zone_angles[zone]
    servo_start = 0.0
    servo_pending = None                               # (명령 시각, 목표각)
    butler_beam, butler_pending = zone, None

    out = {m: np.zeros(len(t)) for m in MODES}
    est_zone = np.zeros(len(t), int)
    servo_trace = np.zeros(len(t))
    butler_trace = np.zeros(len(t), int)
    latency = {"servo": [], "butler": []}
    servo_cmd_t = None

    for k, tk in enumerate(t):
        # 1) 10 Hz로 존 추정 → 2회 연속 동일 판정 시 존 변경(히스테리시스)
        #    빔 스윕은 측정 자체에 시간이 걸리므로(locator.delay) 그만큼 늦게 명령이 나감
        if k % scan_every == 0:
            preds = (preds + [locator.observe(pos[k, 0], pos[k, 1])])[-2:]
            if len(preds) == 2 and preds[0] == preds[1] != zone:
                zone = preds[1]
                t_cmd = tk + locator.delay + cfg.HOST_LATENCY_S
                butler_pending = (t_cmd + cfg.SWITCH_TIME_S, zone, tk)
                servo_pending = (t_cmd + cfg.SERVO_DEADTIME_S, system.zone_angles[zone], tk)
        est_zone[k] = zone

        # 2) 전자식: 스위치 지연 후 즉시 전환
        if butler_pending and tk >= butler_pending[0]:
            butler_beam = butler_pending[1]
            latency["butler"].append(tk - butler_pending[2])
            butler_pending = None

        # 3) 기계식: 데드타임 후 일정 각속도로 회전, 도착 후 안정화 시간
        if servo_pending and tk >= servo_pending[0]:
            servo_target = np.clip(servo_pending[1], -cfg.SERVO_LIMIT_DEG, cfg.SERVO_LIMIT_DEG)
            servo_cmd_t = servo_pending[2]
            servo_pending = None
            servo_start = None
        step = cfg.SERVO_SPEED_DPS * dt
        servo_angle += np.clip(servo_target - servo_angle, -step, step)
        if servo_cmd_t is not None and abs(servo_angle - servo_target) < 1e-9:
            servo_start = servo_start or tk
            if tk - servo_start >= cfg.SERVO_SETTLE_S:
                latency["servo"].append(tk - servo_cmd_t)
                servo_cmd_t = None
        servo_trace[k] = servo_angle
        butler_trace[k] = butler_beam

        for m, st in (("fixed", 0), ("servo", servo_angle), ("butler", butler_beam)):
            out[m][k] = system.gain(m, az[k], st)

    shadow = 0.0 if channel is None else channel.shadow_at(pos[:, 0], pos[:, 1])
    for m in MODES:
        out[m] = env.received_power_dbm(pos[:, 0], pos[:, 1], out[m], shadow_db=shadow)
    if channel is not None and cfg.BEAM_DEV_IS_REAL:
        dev = channel.beam_dev_at(pos[:, 0], pos[:, 1])
        out["butler"] = out["butler"] + dev[np.arange(len(t)), butler_trace]
    oracle = {m: system.oracle(m, pos[:, 0], pos[:, 1], channel)[1] for m in ("servo", "butler")}
    return dict(t=t, pos=pos, rx=out, true_zone=tz, est_zone=est_zone, oracle=oracle,
                servo_angle=servo_trace, butler_beam=butler_trace, latency=latency)


class BeamSweep:
    """방식 B — 버틀러 빔 스윕: SP4T로 4빔을 차례로 송신하고, 사용자 단말이 빔별 수신 세기를
    측정해 가장 센 빔(=존)을 고른다. 앵커·캘리브레이션 불필요 (5G/6G 빔 관리와 같은 원리).
    사용자 단말에 5.8 GHz 수신기가 필요하다는 점이 하드웨어 측 비용."""
    name = "빔 스윕"
    delay = 4 * cfg.SWEEP_DWELL_S

    def __init__(self, system, rng, channel=None):
        """channel: 평가할 환경의 env.LinkChannel. 없으면 새로 만든다 (전시·데모 호환)."""
        self.system, self.rng = system, rng
        self.channel = env.LinkChannel(rng) if channel is None else channel

    def measure(self, x, y, n_avg=None):
        """빔별 수신 세기 측정값 [dBm], shape (..., 4): 실제 빔별 전력 + 샘플 잡음 평균, 1 dB 양자화."""
        n_avg = cfg.SWEEP_SAMPLES if n_avg is None else n_avg
        p = self.system.candidate_powers("butler", x, y, self.channel)
        if not cfg.BEAM_DEV_IS_REAL:                 # 이전 동작: 빔별 편차는 측정 오차로만
            p = p + self.channel.beam_dev_at(x, y)
        noise = self.rng.normal(0, cfg.FADING_SIGMA_DB, p.shape + (n_avg,)).mean(-1)
        return np.round(p + noise)

    def observe(self, x, y):
        m = self.measure(x, y)
        return int(np.flatnonzero(m == m.max())[0]) if np.ndim(m) == 1 else m.argmax(-1)

    def predict_static(self, x, y):
        return self.measure(x, y).argmax(-1)


def servo_worst_case_latency(system):
    """가장 큰 전환(왼쪽 끝 빔 ↔ 오른쪽 끝 빔)의 구동 지연."""
    span = system.zone_angles[-1] - system.zone_angles[0]
    return (cfg.HOST_LATENCY_S + cfg.SERVO_DEADTIME_S + span / cfg.SERVO_SPEED_DPS
            + cfg.SERVO_SETTLE_S)
