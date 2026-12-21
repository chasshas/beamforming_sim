"""빔 지향 방식 3종(고정 / 기계식 서보 / 전자식 버틀러)과 폐루프 시간 시뮬레이션."""
import numpy as np

import antenna as ant
import channel as ch
import config as cfg
import environment as env

MODES = ["fixed", "servo", "butler"]
MODE_LABEL = {"fixed": "고정 빔", "servo": "기계식 (서보)", "butler": "전자식 (버틀러)"}
MODE_COLOR = {"fixed": "#888888", "servo": "#1f77b4", "butler": "#d62728"}


class BeamSystem:
    """방식별 수평면 이득 테이블. 서보는 배열 전체를 회전, 버틀러는 4개 고정 빔 중 선택."""

    def __init__(self, substrate=cfg.FINAL_SUBSTRATE, channel=None):
        """channel: None이면 이상 채널(기존 모델), channel.RealChannel이면 현실 채널."""
        self.channel = ch.IdealChannel() if channel is None else channel
        fill = self.channel.null_fill_db
        self.design = ant.design_patch(cfg.SUBSTRATES[substrate])
        eff = self.design["efficiency"]
        self.az = np.arange(-180, 180.01, 0.1)
        self.g_broadside = ant.gain_pattern_dbi(ant.steering_weights(0), self.az, eff,
                                                cfg.SPLITTER_LOSS_DB, null_fill_db=fill)
        beams, self.beam_angles, self.port_phase = ant.butler_beams()
        self.g_butler = [ant.gain_pattern_dbi(w, self.az, eff, cfg.BUTLER_LOSS_DB, null_fill_db=fill)
                         for w in beams]
        self.zone_angles = self.beam_angles            # 서보도 같은 4방향을 지향 (좌표 추정 없음)
        front = np.abs(self.az) <= 90                  # 확산 산란용: 전방 반구 선형 평균 이득
        lin_mean = lambda g: 10 * np.log10(np.mean(10 ** (g[front] / 10)))
        self.mean_gain_dbi = {"fixed": lin_mean(self.g_broadside), "servo": lin_mean(self.g_broadside),
                              "butler": np.array([lin_mean(g) for g in self.g_butler])}

    def _interp(self, table, az):
        return np.interp((np.asarray(az) + 180) % 360 - 180, self.az, table)

    def gain(self, mode, az, state):
        """state: 서보=현재 회전각[deg], 버틀러=선택 빔 index, 고정=무시."""
        if mode == "fixed":
            return self._interp(self.g_broadside, az)
        if mode == "servo":
            return self._interp(self.g_broadside, np.asarray(az) - state)
        if np.ndim(state) == 0:
            return self._interp(self.g_butler[int(state)], az)
        az_b, s_b = np.broadcast_arrays(np.asarray(az, float), np.asarray(state).astype(int))
        out = np.empty(az_b.shape)
        for b in range(len(self.g_butler)):
            m = s_b == b
            out[m] = self._interp(self.g_butler[b], az_b[m])
        return out

    def state_for_zone(self, mode, zone):
        return {"fixed": 0, "servo": self.zone_angles[zone], "butler": zone}[mode]

    def beam_states(self, mode):
        """방식별 선택 가능한 빔 상태 (서보도 버틀러와 같은 4방향만 지향)."""
        return {"fixed": [0], "servo": list(self.zone_angles), "butler": [0, 1, 2, 3]}[mode]

    def _mean_gain(self, mode, state):
        g = self.mean_gain_dbi[mode]
        return g[np.asarray(state).astype(int)] if mode == "butler" else g

    def rx_power(self, mode, x, y, state, *, coherent=False, blockers=None, paths=None,
                 tx_dbm=cfg.TX_POWER_DBM):
        """위치 (x, y)에서 빔 상태 state로 받은 전력 [dBm].
        coherent=False: 경로 전력 합(국소 평균), True: 경로 위상까지 더한 순간값(소규모 페이딩 포함)."""
        x, y = np.asarray(x, float), np.asarray(y, float)
        if not self.channel.realistic:                 # 기존 계산 순서 그대로 (회귀 정확성)
            p = env.received_power_dbm(x, y, self.gain(mode, env.azimuth_deg(x, y), state))
            return p if tx_dbm == cfg.TX_POWER_DBM else p + (tx_dbm - cfg.TX_POWER_DBM)
        c = self.channel
        p = c.paths(x, y) if paths is None else paths
        s = np.asarray(state)
        g = self.gain(mode, p.az_dep, s[..., None] if s.ndim else state)
        pp = c.base_dbm(p, tx_dbm, blockers) + g
        dif = c.diffuse_dbm(p, tx_dbm, self._mean_gain(mode, state))
        field = c.diffuse_field(p.rx[..., 0], p.rx[..., 1]) if (coherent and dif is not None) else None
        return ch.combine_dbm(pp, p.phase if coherent else None, dif, field, coherent)

    def _mask(self, P, X, Y):
        room = self.channel.room
        if room is not None and room.boxes:
            P = np.where(room.inside_any(X, Y), np.nan, P)
        return P

    def oracle_map(self, mode, X, Y):
        """각 위치에서 가장 센 빔(오라클)의 국소 평균 전력과 그 빔의 beam_states 인덱스 (장애물 안 = nan / -1)."""
        p = self.channel.paths(X, Y) if self.channel.realistic else None
        allp = np.stack([self.rx_power(mode, X, Y, s, paths=p) for s in self.beam_states(mode)], -1)
        idx = np.argmax(allp, -1)
        best = self._mask(np.take_along_axis(allp, idx[..., None], -1)[..., 0], X, Y)
        return best, np.where(np.isnan(best), -1, idx)

    def coverage_map(self, mode, X, Y, zone_map=None):
        """각 위치에서 (해당 존으로 빔을 돌렸을 때) 수신 전력 [dBm]."""
        az = env.azimuth_deg(X, Y)
        zones = env.true_zone(X, Y) if zone_map is None else zone_map
        if not self.channel.realistic:                 # 기존 계산 그대로 (회귀 정확성)
            g = np.zeros_like(X)
            for z in range(4):
                m = zones == z
                g[m] = self.gain(mode, az[m], self.state_for_zone(mode, z))
            return env.received_power_dbm(X, Y, g)
        X, Y = np.asarray(X, float), np.asarray(Y, float)
        p = self.channel.paths(X, Y)
        P = np.full(X.shape, np.nan)
        for z in range(4):
            m = zones == z
            if np.any(m):
                pz = ch.Paths(*(a[m] for a in p))
                P[m] = self.rx_power(mode, X[m], Y[m], self.state_for_zone(mode, z), paths=pz)
        return self._mask(P, X, Y)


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


def simulate_closed_loop(system, locator, path=DEFAULT_PATH, speed=1.0, dt=0.005, *, crowd=None, rng=None):
    """locator: env.RssiLocator(방식 A) 또는 BeamSweep(방식 B). observe(x, y) → 존 추정.
    현실 채널(system.channel.realistic)이면 추가로: 진행 방향 기준 사용자 몸 차단, crowd(channel.Crowd)의
    다른 사람 차단, 서보 위치 오차, 간섭원 on/off, 경로 위상 합성(소규모 페이딩), SINR·PHY 속도. rng 필수."""
    real = system.channel.realistic
    if real and rng is None:
        raise ValueError("현실 채널 폐루프에는 rng가 필요합니다")
    t, pos = walk(path, speed, dt)
    az = env.azimuth_deg(pos[:, 0], pos[:, 1])
    tz = env.true_zone(pos[:, 0], pos[:, 1])
    if real:
        vel = np.gradient(pos, axis=0)
        facing = np.degrees(np.arctan2(vel[:, 0], vel[:, 1]))
        people = crowd.positions(t) if crowd is not None else None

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
            if real:
                bk = ch.Blockers(facing[k], None if people is None else people[k])
                preds = (preds + [locator.observe(pos[k, 0], pos[k, 1], blockers=bk)])[-2:]
            else:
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
            tgt = servo_pending[1] + (rng.uniform(-cfg.SERVO_ERR_DEG, cfg.SERVO_ERR_DEG) if real else 0)
            servo_target = np.clip(tgt, -cfg.SERVO_LIMIT_DEG, cfg.SERVO_LIMIT_DEG)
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

    states = {"fixed": np.zeros(len(t)), "servo": servo_trace, "butler": butler_trace}
    res = dict(t=t, pos=pos, rx=out, true_zone=tz, est_zone=est_zone,
               servo_angle=servo_trace, butler_beam=butler_trace, latency=latency)
    if not real:                                       # 기존 계산 그대로 (회귀 정확성)
        for m in MODES:
            out[m] = env.received_power_dbm(pos[:, 0], pos[:, 1], system.gain(m, az, states[m]))
        return res

    # 현실 채널: 상태 기록이 끝난 뒤 전체 시간축을 한 번에 계산 (수신 전력은 판정에 되먹임되지 않음)
    x, y = pos[:, 0], pos[:, 1]
    paths = system.channel.paths(x, y)
    blockers = ch.Blockers(facing, people)
    for m in MODES:
        out[m] = system.rx_power(m, x, y, states[m], coherent=True, blockers=blockers, paths=paths)
    res["blocked"] = (ch.blockage_loss_db(paths, ch.Blockers(people=people))[:, 0] > 0
                      if people is not None else np.zeros(len(t), bool))
    frames = int(np.ceil(len(t) / scan_every))
    on = np.repeat(rng.random(frames) < cfg.INTERF_DUTY, scan_every)[:len(t)]
    i_dbm = np.where(on, ch.interference_dbm(x, y, system.channel.room), -np.inf)
    n_dbm = ch.noise_floor_dbm()
    res["interf_on"] = on
    res["sinr"] = {m: ch.sinr_db(out[m], i_dbm, n_dbm) for m in MODES}
    res["rate"] = {m: ch.phy_rate_mbps(res["sinr"][m]) for m in MODES}
    return res


class BeamSweep:
    """방식 B — 버틀러 빔 스윕: SP4T로 4빔을 차례로 송신하고, 사용자 단말이 빔별 수신 세기를
    측정해 가장 센 빔(=존)을 고른다. 앵커·캘리브레이션 불필요 (5G/6G 빔 관리와 같은 원리).
    사용자 단말에 5.8 GHz 수신기가 필요하다는 점이 하드웨어 측 비용."""
    name = "빔 스윕"
    delay = 4 * cfg.SWEEP_DWELL_S

    def __init__(self, system, rng):
        self.system, self.rng = system, rng
        self.real = system.channel.realistic
        if not self.real:                              # 현실 채널에서는 기하·페이딩이 빔별 편차를 만든다
            self.beam_shadow = env.ShadowMaps(rng, 4, cfg.BEAM_SHADOW_SIGMA_DB)

    def measure(self, x, y, n_avg=cfg.SWEEP_SAMPLES, blockers=None):
        """빔별 수신 세기 [dBm], shape (..., 4)."""
        x, y = np.asarray(x, float), np.asarray(y, float)
        if self.real:
            p = self.system.channel.paths(x, y)
            P = np.stack([self.system.rx_power("butler", x, y, b, coherent=True, blockers=blockers, paths=p)
                          for b in range(4)], axis=-1)
            noise = self.rng.normal(0, cfg.REAL_SWEEP_NOISE_DB, P.shape + (n_avg,)).mean(-1)
            return np.round(P + noise)
        az = env.azimuth_deg(x, y)
        g = np.stack([self.system.gain("butler", az, b) for b in range(4)], axis=-1)
        p = env.received_power_dbm(x[..., None], y[..., None], g) + self.beam_shadow.at(x, y)
        noise = self.rng.normal(0, cfg.FADING_SIGMA_DB, p.shape + (n_avg,)).mean(-1)
        return np.round(p + noise)

    def observe(self, x, y, *, blockers=None):
        m = self.measure(x, y, blockers=blockers)
        return int(np.flatnonzero(m == m.max())[0]) if np.ndim(m) == 1 else m.argmax(-1)

    def predict_static(self, x, y):
        return self.measure(x, y).argmax(-1)


def servo_worst_case_latency(system):
    """가장 큰 전환(왼쪽 끝 빔 ↔ 오른쪽 끝 빔)의 구동 지연."""
    span = system.zone_angles[-1] - system.zone_angles[0]
    return (cfg.HOST_LATENCY_S + cfg.SERVO_DEADTIME_S + span / cfg.SERVO_SPEED_DPS
            + cfg.SERVO_SETTLE_S)
