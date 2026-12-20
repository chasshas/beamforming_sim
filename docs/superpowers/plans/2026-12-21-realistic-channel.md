# 현실 채널 모델 구현 계획

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** 5.8 GHz 빔 링크와 위치 추정에 장애물, 벽 반사, 확산 산란, 사람 몸 차단, 잡음과 간섭을 넣는다. 그 결과를 이상 조건과 나란히, 20개 무작위 배치의 평균 ± 95% 신뢰구간으로 보고한다.

**Architecture:** 새 `channel.py`가 경로 목록(LOS + 벽 1차 반사)을 만들고, 경로마다 재질 손실을 계산하고, 경로를 합성한다. 기존 모델은 `IdealChannel`(LOS 1개, n=2.5)로 감싸서 숫자가 그대로 유지되게 한다. `BeamSystem`은 채널 객체를 받는다(기본값은 이상 채널). 그래서 전시와 데모는 바뀌지 않는다. 현실 실험과 몬테카를로는 `experiments_real.py`에 두고, `main.py`가 이상 실험 뒤에 호출한다.

**Tech Stack:** Python 3, numpy, scipy, matplotlib (런타임). 테스트는 pytest를 쓴다 (개발 전용, `requirements-dev.txt`).

**Spec:** `docs/superpowers/specs/2026-12-21-realistic-channel-design.md`

## Global Constraints

- 런타임 의존성은 numpy, scipy, matplotlib, pillow만 쓴다. pytest는 `requirements-dev.txt`에만 넣는다.
- `exhibit.py`와 `demo.py`는 수정하지 않는다. 동작(스냅샷 PNG, GIF)이 바이트 단위로 같아야 한다 (Task 11에서 확인).
- 이상 모드 결과는 Task 0의 기준값과 일치해야 한다. 그러려면 이상 경로에서 **난수 소비 순서가 바뀌면 안 된다.** 새 기능이 꺼져 있을 때는 rng를 한 번도 호출하지 않는다.
- 현실 실험은 `main.py`의 전역 `rng`를 쓰지 않는다. `np.random.default_rng(cfg.REAL_SEED + i)` 형태로 자체 rng를 만든다.
- `python main.py` 전체 실행 시간은 3분 이내여야 한다. `--ideal-only`는 지금처럼 빨라야 한다.
- 손실 이중 계산 금지: 현실 모드는 자유공간(n = `cfg.REAL_PL_EXP` = 2.0)에 명시적인 손실을 더한다.
- **확인하지 않은 출처를 쓰지 않는다.** 모든 현실 채널 파라미터에 `# 출처: 문헌, 표/조항` 주석을 단다. 직접 확인하지 못한 출처는 `# 출처: … (검증 필요)`로 표시하고, Task 11에서 확인하거나 교체한다.
- 그림과 문서는 한국어로 쓰고 기존 스타일(맑은 고딕, `st.MODE_COLOR`, `SWEEP_COLOR`)을 따른다. 현실 그림은 기존 파일 이름 뒤에 `b`를 붙인다 (예: `04b_coverage_maps_realistic.png`).
- 좌표계는 기존과 같다. AP는 (0, 0)에 있고 +y를 향한다. 방위각은 `atan2(x, y)`로 계산하며 오른쪽이 +이다. 방 경계는 x ∈ [−6, 6], y ∈ [0, 10]이고, 수신 격자는 기존처럼 y ≥ 0.5이다.

## Review Focus

1. **장애물 안쪽 격자점:** 수신 격자점이 기둥이나 캐비닛 안에 떨어지는 경우. 이 점들은 커버 면적과 정확도의 분모에서 빠져야 하고, 지도에는 회색으로 칠한다. → Task 2 `test_inside_any`, Task 9 `test_metrics_exclude_inside_points`
2. **축에 평행한 광선:** x나 y 성분이 0인 광선이 상자를 지날 때 0으로 나누면 안 된다. 현관 정면 경로(x=0)가 흔하다. → Task 2 `test_chord_axis_parallel`
3. **금속:** 금속 투과는 NaN이나 경고 없이 큰 유한 손실(≥ 60 dB)이어야 한다. → Task 1 `test_metal_blocks_without_nan`
4. **배치 생성 실패:** 무작위 배치 생성이 규칙을 만족하지 못할 때 무한 루프에 빠지지 않고 `RuntimeError`를 내야 한다. → Task 3 `test_random_room_gives_up`
5. **배치 1개:** `--layouts 1`일 때 신뢰구간 계산이 터지지 않아야 한다. lo = hi = 평균으로 둔다. → Task 9 `test_ci95_single_value`

---

## 파일 구조

| 파일 | 책임 |
|---|---|
| `channel.py` (새로 만듦) | 재질(P.2040 슬래브), 기하(`Box`, `Room`, 선분-상자 교차), 경로(`Paths`, `IdealChannel`, `RealChannel`), 합성, 몸 차단(`Blockers`, `Crowd`), 잡음·간섭·PHY 속도 |
| `rooms.py` (새로 만듦) | 기준 방, 무작위 배치 생성 |
| `experiments_real.py` (새로 만듦) | 배치별 지표, 몬테카를로, 신뢰구간과 판정, 현실 그림 04b/05b/06b/07b/08/09 |
| `config.py` (수정) | 현실 채널 절 추가 (출처 주석 포함) |
| `antenna.py` (수정) | `gain_pattern_dbi`에 `null_fill_db` 인자 추가 |
| `environment.py` (수정) | `RealRssiField` 추가, `RssiField.sample`과 `RssiLocator.observe`에 `blockers` 인자, `RssiLocator`에 샘플 손실 기능 |
| `steering.py` (수정) | `BeamSystem(channel)`, `rx_power`, `oracle_map`, `beam_states`, `BeamSweep` 현실 측정, `simulate_closed_loop` 현실 기능 |
| `main.py` (수정) | `--ideal-only`, `--layouts`, 현실 실험 호출, 두 열 요약 |
| `tests/` (새로 만듦) | `test_channel.py`, `test_rooms.py`, `test_regression.py`, `test_measure.py`, `test_loop.py`, `test_experiments.py`, `make_baseline.py`, `data/` |

---

### Task 0: 개발 환경과 이상 모드 기준값

**Files:**
- Create: `requirements-dev.txt`, `tests/__init__.py` (빈 파일), `tests/make_baseline.py`, `tests/data/baseline.npz`, `tests/data/ideal_baseline_summary.md`
- Modify: `.gitignore`

- [ ] **Step 1: 가상환경**

`requirements-dev.txt` 내용: `-r requirements.txt` 다음 줄에 `pytest`. `.gitignore`에 `.venv/`를 추가한다.

Run: `python3 -m venv .venv && .venv/bin/pip install -q -r requirements-dev.txt && .venv/bin/python -c "import scipy, pytest; print('ok')"`
Expected: `ok`

이후 모든 명령은 `.venv/bin/python`으로 실행한다.

- [ ] **Step 2: `tests/make_baseline.py` 작성 (코드를 바꾸기 전에 실행해야 한다)**

`np.random.default_rng(cfg.RNG_SEED)` 하나로 아래를 순서대로 계산해 `tests/data/baseline.npz`(압축, float64)에 저장한다.

- `system = st.BeamSystem()`
- 격자 0.1 m에서 `cov_{fixed,servo,butler}` = `system.coverage_map(m, X, Y)`
- `field = env.RssiField(rng)`, `clf = env.ZoneClassifier().fit(field, rng)`, `sweep = st.BeamSweep(system, rng)`
- 격자 0.2 m에서 `pz_rssi` = `env.RssiLocator(field, clf).predict_static(...)`, `pz_sweep` = `sweep.predict_static(...)`
- `res = st.simulate_closed_loop(system, env.RssiLocator(field, clf))`, `sw = st.simulate_closed_loop(system, sweep)`
  - 저장: `loop_rssi_{fixed,servo,butler}`, `loop_sweep_butler`, `loop_rssi_est`, `loop_sweep_est`, `loop_rssi_servo_angle`

Run: `.venv/bin/python tests/make_baseline.py && .venv/bin/python main.py && cp results/summary.md tests/data/ideal_baseline_summary.md && git diff --stat results/summary.md`
Expected: npz 파일이 생긴다. `git diff`가 비어 있으면 현재 코드가 이 기계에서 커밋된 결과를 재현한다는 뜻이다. 차이가 있으면 새로 생성된 파일이 기준값이 된다. 차이 내용을 보고서에 적어 두고, `results/`의 변경은 되돌린다 (`git checkout -- results`).

- [ ] **Step 3: 전시·데모 기준 산출물 (커밋하지 않음)**

Run: `.venv/bin/python exhibit.py --snapshot "$SCRATCH/base_shots" && .venv/bin/python demo.py --save base_demo.gif --speed 4 && mv results/base_demo.gif "$SCRATCH/" && shasum "$SCRATCH"/base_shots/*.png "$SCRATCH"/base_demo.gif > "$SCRATCH/base_hashes.txt"`
(`$SCRATCH`는 세션 스크래치 디렉터리)
Expected: PNG 8장과 GIF의 해시가 기록된다.

- [ ] **Step 4: Commit**

```bash
git add .gitignore requirements-dev.txt tests/__init__.py tests/make_baseline.py tests/data/
git commit -m "테스트 환경과 이상 모드 기준값 추가"
```

---

### Task 1: 재질과 슬래브 모델

**Files:**
- Create: `channel.py`, `tests/test_channel.py`
- Modify: `config.py`

**Interfaces:**
- Produces:
  - `cfg.MATERIALS: dict[str, tuple[a, b, c, d]]`: ITU-R P.2040 표 3. εr′ = a·f^b, σ = c·f^d (f는 GHz)
  - `channel.complex_permittivity(material: str, freq_hz: float) -> complex`: η = εr′ − j·17.98·σ/f_GHz
  - `channel.slab_coefficients(material: str, thickness_m: ndarray|float, freq_hz: float, incidence_rad: ndarray|float = 0.0) -> tuple[ndarray, ndarray]`: 복소 (R, T), TE 편파
  - `channel.loss_db(coef: ndarray) -> ndarray`: −20·log10(max(|coef|, 1e-10)). 상한은 200 dB이다.

- [ ] **Step 1: `config.py`에 재질 추가**

`# ---------------- 현실 채널 ----------------` 절을 새로 만든다. 값은 아래와 같고, 반드시 P.2040 표 3과 대조해 확인한다.

P.2040은 개정판마다 표 3 값이 다르다 (예: -1판 콘크리트 5.31 / 0.0326 / 0.8095). 아래는 -2판 이후 값이다. 확인한 개정판 번호를 주석에 적는다.

```python
MATERIALS = {            # 출처: ITU-R P.2040-3, Table 3 (εr' = a·f^b, σ = c·f^d, f [GHz])
    "concrete":     (5.24, 0.0, 0.0462, 0.7822),
    "plasterboard": (2.73, 0.0, 0.0085, 0.9395),
    "wood":         (1.99, 0.0, 0.0047, 1.0718),
    "glass":        (6.31, 0.0, 0.0036, 1.3394),
    "metal":        (1.0,  0.0, 1e7,    0.0),
}
```

- [ ] **Step 2: 실패하는 테스트 작성** (`tests/test_channel.py`)

```python
def test_concrete_20cm_transmission_near_3gpp():      # 3GPP 38.901 콘크리트 5+4f ≈ 28 dB @5.8 GHz
    _, T = ch.slab_coefficients("concrete", 0.20, 5.8e9)
    assert 15 <= ch.loss_db(T) <= 35

def test_glass_12mm_transmission_small():              # 3GPP 유리 2+0.2f ≈ 3.2 dB
    _, T = ch.slab_coefficients("glass", 0.012, 5.8e9)
    assert 0.3 <= ch.loss_db(T) <= 6

def test_concrete_reflection_normal_and_grazing():
    R0, _ = ch.slab_coefficients("concrete", 0.20, 5.8e9, 0.0)
    R85, _ = ch.slab_coefficients("concrete", 0.20, 5.8e9, np.radians(85))
    assert 4 <= ch.loss_db(R0) <= 12 and ch.loss_db(R85) < ch.loss_db(R0)

def test_metal_blocks_without_nan():                   # Review Focus 3
    with np.errstate(all="raise"):
        R, T = ch.slab_coefficients("metal", np.array([0.001, 0.5]), 5.8e9)
    assert np.all(np.isfinite(ch.loss_db(T))) and np.all(ch.loss_db(T) >= 60)
    assert np.all(ch.loss_db(R) < 0.5)

def test_slab_vectorized_shapes():
    R, T = ch.slab_coefficients("wood", np.full((3, 4), 0.02), 2.44e9, np.zeros((3, 4)))
    assert R.shape == T.shape == (3, 4)
```

(`import numpy as np`, `import channel as ch`)

- [ ] **Step 3: 테스트 실패 확인**

Run: `.venv/bin/python -m pytest tests/test_channel.py -v`
Expected: FAIL (`ModuleNotFoundError: channel`)

- [ ] **Step 4: 구현** (`channel.py`)

슬래브 공식 (P.2040 §3.4, TE):

```
s = sqrt(η − sin²θ)                  # 주값 제곱근 (Im ≤ 0 → 감쇠)
R' = (cosθ − s) / (cosθ + s)
q  = 2π·d·s / λ
R  = R'·(1 − e^{−j2q}) / (1 − R'²·e^{−j2q})
T  = (1 − R'²)·e^{−jq} / (1 − R'²·e^{−j2q})
```

금속(σ = 1e7)에서도 지수의 실수부가 음수이므로 넘침은 생기지 않는다. 다만 `np.errstate(under="ignore")`로 언더플로 경고는 막는다.

- [ ] **Step 5: 테스트 통과 확인**

Run: `.venv/bin/python -m pytest tests/test_channel.py -v`
Expected: 5 passed. 콘크리트나 유리 값이 범위를 벗어나면 먼저 표 3의 값을 다시 확인한다.

- [ ] **Step 6: Commit** — `git commit -m "P.2040 재질 슬래브 모델"` (`channel.py config.py tests/test_channel.py`)

---

### Task 2: 방 기하와 경로 (IdealChannel / RealChannel)

**Files:**
- Modify: `channel.py`, `config.py`, `tests/test_channel.py`

**Interfaces:**
- Consumes: Task 1 함수들
- Produces:
  - `Box(x0, y0, x1, y1, material)`: frozen dataclass, 축 정렬 직사각형
  - `Room(walls: dict[str, tuple[str, float]], boxes: tuple[Box, ...])`
    - `walls` 키는 `"left"` (x = cfg.ROOM_X[0]), `"right"` (x = cfg.ROOM_X[1]), `"back"` (y = cfg.ROOM_Y[1])
    - `Room.inside_any(x, y) -> bool ndarray`
  - `chord_lengths(p0: (...,2), p1: (...,2), box: Box) -> (...)`: 선분이 상자 안을 지나는 길이 (Liang–Barsky)
  - `Paths`: NamedTuple, 필드는 모두 ndarray
    - `rx (...,2)`, `via (...,P,2)`, `az_dep (...,P)` [deg], `arr_az (...,P)` [deg]
    - `length (...,P)` [m], `loss_db (...,P)`, `phase (...,P)` [rad]
    - `arr_az`는 수신점에서 본 들어오는 파의 출발 방향이다. LOS는 AP 쪽, 반사는 반사점 쪽.
  - `IdealChannel(freq=cfg.FREQ)`
    - 속성: `realistic=False`, `pl_exp=cfg.PL_EXP`, `null_fill_db=cfg.NULL_FILL_DB`, `diffuse_loss_db=None`, `tx_pos=(0,0)`, `room=None`
    - `paths(x, y)`: P = 1, `loss_db = 0`, `phase = 0`
  - `RealChannel(room, freq=cfg.FREQ, rng=None, tx_pos=(0.0, 0.0), reflections=True, diffuse=True)`
    - 속성: `realistic=True`, `pl_exp=cfg.REAL_PL_EXP`, `null_fill_db=cfg.REAL_NULL_FILL_DB`
    - `diffuse_loss_db` = `cfg.DIFFUSE_LOSS_DB` (diffuse가 켜졌을 때) 아니면 `None`
    - `paths(x, y)`: P = 4이고 순서는 [LOS, left, right, back]. `reflections=False`이면 P = 1.

- [ ] **Step 1: `config.py`에 벽, 기준 상자, 경로손실 지수, 영점 채움 추가**

```python
WALLS = {"left": ("concrete", 0.20), "right": ("concrete", 0.20), "back": ("concrete", 0.20)}
REF_BOXES = [  # (x0, y0, x1, y1, 재질) — 가상 사무실 기준 방 (설계자 결정)
    (-2.7, 4.3, -2.3, 4.7, "concrete"),   # 기둥
    ( 2.8, 6.3,  3.2, 6.7, "concrete"),   # 기둥
    (-6.0, 7.0, -2.5, 7.012, "glass"),    # 유리 칸막이 12 mm
    ( 4.4, 2.5,  5.0, 3.7, "metal"),      # 캐비닛
    (-5.0, 2.0, -4.4, 3.2, "metal"),      # 캐비닛
    (-1.0, 8.8,  1.0, 9.2, "wood"),       # 책장
]
REAL_PL_EXP = 2.0          # 출처: 자유공간 (Friis). 잡동사니 손실은 장애물로 명시
REAL_NULL_FILL_DB = -40.0  # 패턴 영점 바닥 (확산 산란은 DIFFUSE_LOSS_DB로 따로 더함)
```

- [ ] **Step 2: 실패하는 테스트 작성**

```python
def test_chord_through_box_and_miss():
    b = ch.Box(-1, 4, 1, 6, "concrete")
    assert np.isclose(ch.chord_lengths(np.array([0, 0.]), np.array([0, 10.]), b), 2.0)
    assert ch.chord_lengths(np.array([3, 0.]), np.array([3, 10.]), b) == 0
    assert np.isclose(ch.chord_lengths(np.array([0, 0.]), np.array([0, 5.]), b), 1.0)   # 상자 안에서 끝남

def test_chord_axis_parallel():                       # Review Focus 2
    b = ch.Box(-1, 4, 1, 6, "metal")
    with np.errstate(all="raise"):
        out = ch.chord_lengths(np.array([[-5, 5.], [0, 0.]]), np.array([[5, 5.], [0, 3.]]), b)
    assert np.allclose(out, [2.0, 0.0])

def test_inside_any():                                # Review Focus 1
    room = ch.Room(cfg.WALLS, (ch.Box(-1, 4, 1, 6, "metal"),))
    assert room.inside_any(np.array([0, 3.]), np.array([5, 5.])).tolist() == [True, False]

def test_ideal_paths_single_los():
    p = ch.IdealChannel().paths(np.array([3.0]), np.array([4.0]))
    assert p.length.shape == (1, 1) and np.isclose(p.length[0, 0], 5.0)
    assert np.isclose(p.az_dep[0, 0], np.degrees(np.arctan2(3, 4)))

def test_real_empty_room_los_is_free_space_and_reflection_lengths():
    room = ch.Room(cfg.WALLS, ())
    p = ch.RealChannel(room, diffuse=False).paths(np.array([2.0]), np.array([5.0]))
    assert p.loss_db[0, 0] == 0
    # 영상법: 송신점 (0,0)의 영상은 오른쪽 벽 x=6 → (12, 0), 뒷벽 y=10 → (0, 20)
    assert np.isclose(p.length[0, 2], np.hypot(10, 5)) and np.isclose(p.length[0, 3], np.hypot(2, 15))
    assert np.all(p.loss_db[0, 1:] > 0)                # 반사 손실

def test_pillar_shadow_adds_loss():
    room = ch.Room(cfg.WALLS, (ch.Box(-0.2, 3, 0.2, 3.4, "concrete"),))
    p = ch.RealChannel(room, diffuse=False).paths(np.array([0.0, 2.0]), np.array([6.0, 6.0]))
    assert p.loss_db[0, 0] > 10 and p.loss_db[1, 0] == 0

def test_tx_on_wall_skips_that_reflection():          # 앵커는 벽 위에 있다
    room = ch.Room(cfg.WALLS, ())
    p = ch.RealChannel(room, 2.44e9, diffuse=False, tx_pos=(6.0, 5.0)).paths(np.array([0.0]), np.array([5.0]))
    assert np.isinf(p.loss_db[0, 2]) and np.isfinite(p.loss_db[0, 1])
```

- [ ] **Step 3: 실패 확인** — Run: `.venv/bin/python -m pytest tests/test_channel.py -v` / Expected: 새 테스트 FAIL

- [ ] **Step 4: 구현**

- **반사 경로:** 송신점을 벽에 대해 대칭 이동(영상)한다. 반사점은 영상과 수신점을 잇는 선분과 벽의 교점이다. 입사각은 벽 법선 기준이고, 반사 손실은 `slab_coefficients(벽 재질, 두께, f, 입사각)`의 R로 구한다. `phase` = −2π·length/λ + angle(R).
- **송신점이 벽 위에 있으면** (거리 < 0.01 m) 그 반사 경로는 `loss_db = inf`로 둔다.
- **상자 손실:** 각 구간(tx→via, via→rx)과 각 상자의 교차 길이 ℓ > 0이면 `loss_db(T(재질, ℓ, f, 0))`을 더한다. 교차 길이를 두께로 쓰고 수직 입사로 근사한다.
- **경계벽 투과:** 구간이 경계벽 선분을 가로지르면 그 벽의 T 손실을 더한다. 방 안의 구간은 해당하지 않고, 방 밖 간섭원에만 해당한다.
- LOS의 `via`는 rx이다.

- [ ] **Step 5: 통과 확인** — Run: 같은 명령 / Expected: 전부 PASS

- [ ] **Step 6: Commit** — `git commit -m "방 기하와 경로 계산 (LOS + 벽 1차 반사)"`

---

### Task 3: 기준 방과 무작위 배치

**Files:**
- Create: `rooms.py`, `tests/test_rooms.py`
- Modify: `config.py`

**Interfaces:**
- Consumes: `channel.Box`, `channel.Room`, `cfg.REF_BOXES`, `cfg.WALLS`
- Produces:
  - `rooms.reference_room() -> Room`
  - `rooms.empty_room() -> Room`
  - `rooms.random_room(rng, max_tries=1000) -> Room`: 상자 모양은 `REF_BOXES`와 같다. 위치는 무작위이고, 방향은 50% 확률로 가로세로를 바꾼다.

- [ ] **Step 1: config 추가** — `N_LAYOUTS = 20`, `REAL_SEED = 2026`, `LAYOUT_AP_CLEARANCE_M = 1.0`, `LAYOUT_ANCHOR_CLEARANCE_M = 0.5`, `LAYOUT_WALL_MARGIN_M = 0.0` (상자가 벽에 붙어도 됨)

- [ ] **Step 2: 실패하는 테스트**

```python
def test_reference_room_matches_config():
    assert len(rooms.reference_room().boxes) == len(cfg.REF_BOXES)

def test_random_room_rules_hold():
    for s in range(200):
        r = rooms.random_room(np.random.default_rng(s))
        for b in r.boxes:
            assert cfg.ROOM_X[0] <= b.x0 < b.x1 <= cfg.ROOM_X[1] and 0 <= b.y0 < b.y1 <= cfg.ROOM_Y[1]
            assert _box_point_dist(b, (0, 0)) >= cfg.LAYOUT_AP_CLEARANCE_M
            assert all(_box_point_dist(b, a) >= cfg.LAYOUT_ANCHOR_CLEARANCE_M for a in cfg.ANCHORS)
        assert not _any_overlap(r.boxes)

def test_random_room_deterministic():
    a, b = (rooms.random_room(np.random.default_rng(5)) for _ in range(2))
    assert a == b

def test_random_room_gives_up():                      # Review Focus 4
    with pytest.raises(RuntimeError):
        rooms.random_room(np.random.default_rng(0), max_tries=0)
```

(`_box_point_dist`, `_any_overlap`는 테스트 파일 안의 작은 도우미다.)

- [ ] **Step 3: 실패 확인 → Step 4: 구현** (상자 하나씩 거절 표본추출, 전체 시도 횟수가 `max_tries`를 넘으면 `RuntimeError`) **→ Step 5: 통과 확인**

Run: `.venv/bin/python -m pytest tests/test_rooms.py -v` / Expected: 4 passed

- [ ] **Step 6: Commit** — `git commit -m "기준 방과 무작위 배치 생성"`

---

### Task 4: BeamSystem을 채널 위에서 동작시키기 (이상 회귀 포함)

**Files:**
- Modify: `antenna.py`, `steering.py`, `channel.py`, `config.py`
- Create: `tests/test_regression.py`, `tests/conftest.py`

**Interfaces:**
- Consumes: Task 2의 `IdealChannel`, `RealChannel`, `Paths`
- Produces:
  - `ant.gain_pattern_dbi(..., null_fill_db=cfg.NULL_FILL_DB)`: `None`이면 영점 채움을 하지 않는다.
  - `channel.combine_dbm(p_dbm: (...,P), phase: (...,P)|None, diffuse_dbm: (...)|None, diffuse_field: (...) complex|None, coherent: bool) -> (...)`
    - P == 1이고 diffuse가 없으면 `p_dbm[..., 0]`을 그대로 돌려준다 (회귀 정확성).
    - 비간섭: 전력 합. 간섭: |Σ 10^(p/20)·e^{jφ} + 10^(d/20)·field|²
  - `Channel.base_dbm(paths, tx_dbm, blockers=None) -> (...,P)`
    - = tx + cfg.RX_GAIN_DBI − path_loss(length, freq, pl_exp) − loss_db − 몸 차단(Task 5, 그 전에는 0)
    - 경로손실은 `env.path_loss_db`를 쓴다.
  - `Channel.diffuse_field(x, y) -> complex (...)`
    - Real: 16개 평면파 합 (`cfg.DIFFUSE_N_WAVES`). 각도와 위상은 생성자에서 rng로 한 번 정한다.
    - Ideal: 0
  - `Channel.diffuse_dbm(paths, tx_dbm, mean_gain_dbi) -> (...)`
    - = tx + mean_gain + RX_GAIN − path_loss(LOS 길이) − diffuse_loss_db
    - Ideal이거나 diffuse가 꺼져 있으면 −inf
  - `BeamSystem(substrate=cfg.FINAL_SUBSTRATE, channel=None)`: `self.channel`. 이득 표는 `channel.null_fill_db`로 만든다. `self.mean_gain_dbi[mode][beam]`은 방위각 [−90°, 90°]에서 선형 평균한 값이다.
  - `BeamSystem.gain(mode, az, state)`: butler에서 `state`가 배열이어도 된다 (원소별로 빔 선택).
  - `BeamSystem.beam_states(mode) -> list`: fixed `[0]`, servo `list(zone_angles)`, butler `[0, 1, 2, 3]`
  - `BeamSystem.rx_power(mode, x, y, state, *, coherent=False, blockers=None, paths=None, tx_dbm=cfg.TX_POWER_DBM) -> dBm (x.shape)`
  - `BeamSystem.coverage_map(mode, X, Y, zone_map=None)`: 시그니처와 의미는 그대로 두고, 내부만 `rx_power`를 쓴다.
  - `BeamSystem.oracle_map(mode, X, Y) -> (P_best, idx_best)`: `beam_states` 가운데 비간섭 전력이 최대인 것

- [ ] **Step 1: config** — `DIFFUSE_LOSS_DB = 15.0` (출처: Degli-Esposti et al., "Measurement and modelling of scattering from buildings", IEEE TAP 2007 — 실내 확산 성분이 정반사보다 10~20 dB 낮음. **검증 필요**), `DIFFUSE_N_WAVES = 16`

- [ ] **Step 2: 실패하는 회귀 테스트** (`tests/test_regression.py`)

기준값은 `tests/conftest.py`에서 읽는다: `BASE = np.load(Path(__file__).parent / "data" / "baseline.npz")`. 테스트 파일은 `from tests.conftest import BASE`로 가져온다.

```python
def test_ideal_coverage_maps_unchanged():
    system = st.BeamSystem()
    _, _, X, Y = env.room_grid()
    for m in st.MODES:
        np.testing.assert_array_equal(system.coverage_map(m, X, Y), BASE[f"cov_{m}"])

def test_ideal_coherent_equals_incoherent():
    system = st.BeamSystem()
    x, y = np.array([1.0, -3.0]), np.array([4.0, 7.0])
    assert np.array_equal(system.rx_power("butler", x, y, 2, coherent=True),
                          system.rx_power("butler", x, y, 2))

def test_real_oracle_beats_or_equals_sector_beam():
    system = st.BeamSystem(channel=ch.RealChannel(rooms.reference_room(), rng=np.random.default_rng(0)))
    _, _, X, Y = env.room_grid(0.5)
    best, idx = system.oracle_map("butler", X, Y)
    assert np.all(best >= system.coverage_map("butler", X, Y) - 1e-9)
    assert set(np.unique(idx)) <= {0, 1, 2, 3}

def test_butler_gain_accepts_state_array():
    system = st.BeamSystem()
    az = np.array([-40.0, 0.0, 40.0])
    st_ = np.array([0, 1, 3])
    assert np.allclose(system.gain("butler", az, st_), [system.gain("butler", a, s) for a, s in zip(az, st_)])
```

- [ ] **Step 3: 실패 확인** — Run: `.venv/bin/python -m pytest tests/test_regression.py -v` / Expected: oracle와 state-array 테스트 FAIL. `assert_array_equal`은 지금도 통과해야 하므로, 이 단계에서 기준값 파일 자체를 검증하는 셈이다.

- [ ] **Step 4: 구현**

- **이상 채널에서 `rx_power`는 `env.received_power_dbm(x, y, self.gain(mode, az, state))`를 그대로 호출한다.** 부동소수 연산 순서가 바뀌면 `assert_array_equal`이 깨지기 때문이다. `base_dbm` 경로는 현실 채널에서만 쓴다.
- `RealChannel(diffuse=True, rng=None)`이면 `ValueError`를 낸다.
- `coverage_map`은 존마다 `rx_power(mode, X[m], Y[m], state_for_zone(mode, z))`를 부른다.
- 현실 채널이면 `room.inside_any`로 걸러진 점을 `np.nan`으로 채운다. 이상 채널은 room이 없으므로 걸러 낼 것이 없다.
- `exhibit.py`가 쓰는 `system.gain`, `system.zone_angles`, `system.coverage_map`의 동작은 바뀌면 안 된다.

- [ ] **Step 5: 통과 확인** — Run: `.venv/bin/python -m pytest tests -v` / Expected: 전부 PASS

- [ ] **Step 6: Commit** — `git commit -m "BeamSystem을 채널 객체 위에서 계산 (이상 결과 동일)"`

---

### Task 5: 사람 몸 차단

**Files:**
- Modify: `channel.py`, `config.py`, `tests/test_channel.py`

**Interfaces:**
- Produces:
  - `Blockers(facing_deg=None, people=None)`: dataclass
    - `facing_deg`: rx 모양으로 브로드캐스트되는 값 또는 None
    - `people`: (K,2) 또는 (..., K, 2) 또는 None
  - `blockage_loss_db(paths, blockers) -> (...,P)`
    - 자기 몸: |wrap(arr_az − facing)| > 180 − `cfg.SELF_BODY_HALF_ANGLE_DEG`이면 `cfg.BODY_LOSS_DB`를 더한다.
    - 다른 사람: 경로의 두 구간 중 하나라도 중심까지 거리 < `cfg.PERSON_RADIUS_M`이면, 사람 한 명당 한 번씩 `cfg.BODY_LOSS_DB`를 더한다.
  - `Channel.base_dbm(..., blockers)`가 이 손실을 포함한다.
  - `Crowd(rng, n=cfg.CROWD_N, speed=cfg.CROWD_SPEED)`
    - 각 사람은 방 안의 무작위 두 점 사이를 왕복한다.
    - `.positions(t: ndarray) -> (T, n, 2)`

- [ ] **Step 1: config**

```python
BODY_LOSS_DB = 15.0             # 출처: 5 GHz 대역 인체 차단 측정 문헌 (검증 필요, Task 11)
SELF_BODY_HALF_ANGLE_DEG = 60.0
PERSON_RADIUS_M = 0.2
CROWD_N = 2
CROWD_SPEED = 1.2
```

- [ ] **Step 2: 실패하는 테스트**

```python
def test_self_body_blocks_paths_from_behind():
    p = ch.IdealChannel().paths(np.array([0.0]), np.array([5.0]))     # AP는 남쪽(az 180°)에 있음
    assert ch.blockage_loss_db(p, ch.Blockers(facing_deg=0.0))[0, 0] == cfg.BODY_LOSS_DB   # 북쪽을 보면 등 뒤
    assert ch.blockage_loss_db(p, ch.Blockers(facing_deg=180.0))[0, 0] == 0

def test_person_on_path_blocks_once():
    p = ch.IdealChannel().paths(np.array([0.0]), np.array([6.0]))
    people = np.array([[0.05, 3.0], [3.0, 3.0]])
    assert ch.blockage_loss_db(p, ch.Blockers(people=people))[0, 0] == cfg.BODY_LOSS_DB

def test_crowd_stays_in_room_and_is_deterministic():
    t = np.linspace(0, 60, 500)
    a = ch.Crowd(np.random.default_rng(1)).positions(t)
    b = ch.Crowd(np.random.default_rng(1)).positions(t)
    assert a.shape == (500, cfg.CROWD_N, 2) and np.array_equal(a, b)
    assert np.all((a[..., 0] >= cfg.ROOM_X[0]) & (a[..., 0] <= cfg.ROOM_X[1]))
```

- [ ] **Step 3: 실패 확인 → Step 4: 구현 → Step 5: 통과 확인** — Run: `.venv/bin/python -m pytest tests -v`

- [ ] **Step 6: Commit** — `git commit -m "사람 몸 차단과 군중 이동 모델"`

---

### Task 6: 잡음, 간섭, PHY 속도

**Files:**
- Modify: `channel.py`, `config.py`, `tests/test_channel.py`

**Interfaces:**
- Produces:
  - `noise_floor_dbm(bw_hz=cfg.BW_HZ, nf_db=cfg.RX_NF_DB) -> float`
  - `interference_dbm(x, y, room, freq=cfg.FREQ) -> (...)`
    - `RealChannel(room, freq, tx_pos=cfg.INTERF_POS, reflections=False, diffuse=False)`의 LOS
    - 0 dBi 안테나, 송신 전력은 `cfg.INTERF_EIRP_DBM`
  - `sinr_db(p_dbm, i_dbm, n_dbm) -> ndarray`
  - `phy_rate_mbps(sinr_db) -> ndarray`: 필요 SINR = `cfg.MCS_SENS_DBM − cfg.MCS_REF_NOISE_DBM`. 만족하는 가장 높은 MCS의 속도를 돌려주고, 하나도 만족하지 않으면 0이다.

- [ ] **Step 1: config**

```python
BW_HZ = 20e6
RX_NF_DB = 7.0                  # 출처: 일반 Wi-Fi 수신기 잡음지수 (검증 필요)
INTERF_POS = (9.0, 5.0)         # 옆방 같은 채널 AP (설계자 결정)
INTERF_EIRP_DBM = 17.0          # (검증 필요: 국내 5.8 GHz 무선랜 출력 기준)
INTERF_DUTY = 0.3
MCS_SENS_DBM = [-82, -79, -77, -74, -70, -66, -65, -64, -59]   # 출처: IEEE 802.11-2016, Table 21-25 (20 MHz)
MCS_RATE_MBPS = [6.5, 13, 19.5, 26, 39, 52, 58.5, 65, 78]      # 출처: IEEE 802.11-2016, 20 MHz 1SS 800 ns GI
MCS_REF_NOISE_DBM = -91.0       # 표준 감도의 가정: −174 + 10·log10(20 MHz) + NF 10 dB
```

- [ ] **Step 2: 실패하는 테스트**

```python
def test_noise_floor_default():
    assert np.isclose(ch.noise_floor_dbm(), -174 + 10 * np.log10(20e6) + 7.0)

def test_phy_rate_steps():
    assert ch.phy_rate_mbps(np.array([0.0, 9.0, 40.0])).tolist() == [0.0, 6.5, 78.0]

def test_interference_through_right_wall_is_attenuated():
    room = rooms.empty_room()
    i_in = ch.interference_dbm(np.array([5.5]), np.array([5.0]), room)
    fspl_only = cfg.INTERF_EIRP_DBM - env.path_loss_db(3.5, cfg.FREQ, 2.0)
    assert i_in[0] < fspl_only - 10
```

- [ ] **Step 3~5:** 실패 확인 → 구현 → 통과 확인 (`.venv/bin/python -m pytest tests -v`)

- [ ] **Step 6: Commit** — `git commit -m "잡음 바닥, 간섭원, 802.11ac PHY 속도"`

---

### Task 7: 현실 채널 위의 위치 추정

**Files:**
- Modify: `environment.py`, `steering.py`, `config.py`
- Create: `tests/test_measure.py`

**Interfaces:**
- Consumes: `RealChannel`, `Blockers`, `combine_dbm`, `env.ShadowMaps`
- Produces:
  - `env.RssiField.sample(x, y, n_avg=1, blockers=None)`: 이상 모드는 blockers를 무시한다.
  - `env.RealRssiField(room, rng)`
    - 앵커마다 `RealChannel(room, cfg.TAG_FREQ, rng, tx_pos=anchor, diffuse=False)`
    - 평균 = 비간섭 합(0 dBi, `cfg.TAG_TX_DBM`) + `ShadowMaps(rng, 3, cfg.REAL_RSSI_RESIDUAL_SHADOW_DB)`
    - `sample()`은 `RssiField`와 같은 시그니처이고, 같은 페이딩(`FADING_SIGMA_DB`)과 1 dB 반올림을 쓴다.
  - `env.RssiLocator(field, clf, drop_prob=0.0, rng=None)`
    - `observe(x, y, *, blockers=None)`
    - 확률 `drop_prob`로 샘플을 잃는다. 잃은 샘플은 버퍼에 넣지 않는다. 버퍼가 비어 있으면 손실을 무시하고 샘플을 넣는다.
    - `drop_prob == 0`이면 rng를 호출하지 않는다.
  - `st.BeamSweep(system, rng)`
    - `system.channel.realistic`이 False면 지금과 같다 (rng 소비 순서 포함).
    - True면 `beam_shadow`를 만들지 않는다. `measure(x, y, n_avg, blockers=None)` = 빔마다 `system.rx_power(..., coherent=True, blockers)` + N(0, `cfg.REAL_SWEEP_NOISE_DB`)의 n_avg 평균을 1 dB로 반올림한 값.
    - `observe(x, y, *, blockers=None)`
  - `make_real_locators(system, room, rng) -> {"rssi": RssiLocator, "sweep": BeamSweep}`: `experiments_real.py`에 둔다 (Task 9). 이 태스크에서는 위의 부품만 만든다.

- [ ] **Step 1: config** — `REAL_RSSI_RESIDUAL_SHADOW_DB = 2.0` (모델링 안 된 잡동사니, 설계자 결정), `REAL_SWEEP_NOISE_DB = 1.0`, `RSSI_DROP_PROB = 0.10` (ESP32 비콘 손실, 검증 필요), `SERVO_ERR_DEG = 2.0` (MG996R 불감대, 검증 필요)

- [ ] **Step 2: 실패하는 테스트** (`tests/test_measure.py`)

```python
def test_ideal_locators_match_baseline():                 # rng 소비 순서 보존
    rng = np.random.default_rng(cfg.RNG_SEED)
    system = st.BeamSystem()
    _, _, X, Y = env.room_grid()                          # make_baseline과 같은 순서로 소비
    field = env.RssiField(rng); clf = env.ZoneClassifier().fit(field, rng); sweep = st.BeamSweep(system, rng)
    _, _, X2, Y2 = env.room_grid(0.2)
    np.testing.assert_array_equal(env.RssiLocator(field, clf).predict_static(X2.ravel(), Y2.ravel()), BASE["pz_rssi"])
    np.testing.assert_array_equal(sweep.predict_static(X2.ravel(), Y2.ravel()), BASE["pz_sweep"])

def test_real_rssi_field_shape_and_wall_effect():
    room = rooms.reference_room()
    f = env.RealRssiField(room, np.random.default_rng(0))
    s = f.sample(np.array([0.0, 1.0]), np.array([5.0, 5.0]))
    assert s.shape == (2, 3) and np.all(np.isfinite(s))

def test_drop_prob_keeps_buffer_nonempty():
    room = rooms.reference_room(); rng = np.random.default_rng(0)
    f = env.RealRssiField(room, rng); clf = env.ZoneClassifier().fit(f, rng)
    loc = env.RssiLocator(f, clf, drop_prob=1.0, rng=rng)
    z = [loc.observe(1.0, 5.0) for _ in range(5)]
    assert len(loc.buf) == 1 and all(0 <= v <= 3 for v in z)

def test_real_sweep_picks_reflection_when_los_blocked():
    # 금속판으로 정면 LOS를 막으면 빔 스윕이 정면 빔이 아닌 빔을 고를 수 있어야 한다 (오라클과 일치)
    room = ch.Room(cfg.WALLS, (ch.Box(-1.5, 3.0, 1.5, 3.1, "metal"),))
    system = st.BeamSystem(channel=ch.RealChannel(room, rng=np.random.default_rng(0), diffuse=False))
    sw = st.BeamSweep(system, np.random.default_rng(1))
    best, idx = system.oracle_map("butler", np.array([[0.3]]), np.array([[6.0]]))
    assert sw.observe(0.3, 6.0) == idx[0, 0]
```

- [ ] **Step 3: 실패 확인 → Step 4: 구현 → Step 5: 통과 확인** — Run: `.venv/bin/python -m pytest tests -v`

마지막 테스트는 잡음 때문에 빔이 근소하게 바뀔 수 있다. 실패하면 오라클 빔과 2등 빔의 전력 차를 출력해 보고, 차이가 1 dB보다 작으면 수신 위치를 차이가 큰 곳으로 옮긴다.

- [ ] **Step 6: Commit** — `git commit -m "현실 채널 위의 RSSI·빔 스윕 측정"`

---

### Task 8: 폐루프 현실 기능

**Files:**
- Modify: `steering.py`, `tests/conftest.py` (fixture `ideal_setup` 추가)
- Create: `tests/test_loop.py`

**Interfaces:**
- Consumes: `Crowd`, `Blockers`, `interference_dbm`, `noise_floor_dbm`, `sinr_db`, `phy_rate_mbps`
- Produces:
  - `simulate_closed_loop(system, locator, path=DEFAULT_PATH, speed=1.0, dt=0.005, *, crowd=None, rng=None) -> dict`
    - 루프는 상태(존 판정, 서보각, 버틀러 빔)만 기록한다. 수신 전력은 루프가 끝난 뒤 `rx_power`로 벡터 계산한다 (`state`는 (T,) 배열).
    - 이상 모드(`system.channel.realistic == False`): 출력 키와 값이 기준값과 같다.
    - 현실 모드에서 추가되는 것:
      - 진행 방향 = facing (자기 몸 차단)
      - `crowd.positions(t)`로 다른 사람 차단
      - locator에 `blockers=` 전달
      - 서보 목표각에 U(±`cfg.SERVO_ERR_DEG`) 오차
      - 간섭원 on/off: 0.1 s 프레임마다 확률 `cfg.INTERF_DUTY`
      - 수신은 간섭 합(coherent=True)으로 계산
      - 출력에 `sinr[mode]`, `rate[mode]`, `blocked` (T,) bool 추가. `blocked`는 LOS가 사람에게 가려졌는지 여부.
    - 현실 모드에서 `rng is None`이면 `ValueError`

- [ ] **Step 1: 실패하는 테스트**

```python
def test_ideal_loop_matches_baseline():
    # make_baseline.py와 같은 순서로 rng를 소비한 뒤 실행
    ...
    for m in st.MODES:
        np.testing.assert_array_equal(res["rx"][m], BASE[f"loop_rssi_{m}"])
    np.testing.assert_array_equal(sw["rx"]["butler"], BASE["loop_sweep_butler"])
    np.testing.assert_array_equal(res["est_zone"], BASE["loop_rssi_est"])

def test_real_loop_outputs_and_requires_rng():
    room = rooms.reference_room()
    system = st.BeamSystem(channel=ch.RealChannel(room, rng=np.random.default_rng(0)))
    loc = st.BeamSweep(system, np.random.default_rng(1))
    with pytest.raises(ValueError):
        st.simulate_closed_loop(system, loc)
    r = st.simulate_closed_loop(system, loc, crowd=ch.Crowd(np.random.default_rng(2)), rng=np.random.default_rng(3))
    assert set(r["sinr"]) == set(st.MODES) and r["rate"]["butler"].shape == r["t"].shape
    assert np.all(np.isfinite(r["rx"]["butler"]))

def test_real_loop_runtime_budget():
    # 몬테카를로 예산: 한 번 실행이 3초 이내 (20배치 × 2방식 ≈ 2분)
    ...
    t0 = time.perf_counter(); st.simulate_closed_loop(...); assert time.perf_counter() - t0 < 3.0
```

(첫 테스트의 `...`는 `test_ideal_locators_match_baseline`의 준비 코드를 `tests/conftest.py`의 fixture `ideal_setup`로 옮겨서 함께 쓴다.)

- [ ] **Step 2: 실패 확인 → Step 3: 구현 → Step 4: 통과 확인** — Run: `.venv/bin/python -m pytest tests -v`

- [ ] **Step 5: Commit** — `git commit -m "폐루프에 몸 차단, 군중, 간섭, 서보 오차 반영"`

---

### Task 9: 배치별 지표, 몬테카를로, 현실 그림

**Files:**
- Create: `experiments_real.py`, `tests/test_experiments.py`

**Interfaces:**
- Consumes: Task 2~8 전부
- Produces:
  - `ci95(values) -> (mean, lo, hi)`: t 분포 (`scipy.stats.t.ppf(0.975, n-1)`). n < 2이면 lo = hi = mean.
  - `verdict(lo, hi, threshold, higher_is_better=True) -> str`
    - 구간 전체가 통과 쪽이면 `"✅ 통과"`
    - 구간 전체가 미달 쪽이면 `"❌ 미달"`
    - 걸치면 `"⚠️ 경계"`
  - `make_real_locators(system, room, rng) -> dict`
  - `evaluate_layout(room, seed, res=0.2, closed_loop=True) -> dict[str, float]`. 키는 아래와 같다.
    - 커버리지: `cov_fixed`, `cov_servo_oracle`, `cov_butler_oracle`, `cov_servo_rssi`, `cov_butler_rssi`, `cov_butler_sweep`, `cov_body_random`
    - 존 판별: `acc_rssi`, `acc_sweep`, `oracle_match_rssi`, `oracle_match_sweep`, `sel_loss_rssi`, `sel_loss_sweep`
    - 개선율: `improvement` = min(서보 RSSI, 버틀러 RSSI, 버틀러 스윕 커버리지) / cov_fixed − 1
    - 폐루프 (closed_loop일 때): `loop_outage_{fixed,servo_rssi,butler_rssi,butler_sweep}`, `loop_mean_{…}`, `loop_rate_{…}`, `lat_servo_max`, `lat_butler_max`, `lat_sweep_max`, `track_acc_rssi`, `track_acc_sweep`
    - 모든 비율은 `room.inside_any`인 점을 제외하고 계산한다.
    - `sel_loss_*`는 오라클 빔과 다른 빔을 고른 점에서의 손실(dB) 중앙값이다. 그런 점이 없으면 0.
  - `run_monte_carlo(n_layouts=cfg.N_LAYOUTS) -> dict[str, list[float]]`: 배치 i는 `rooms.random_room(default_rng(cfg.REAL_SEED + i))`, 평가 seed는 `cfg.REAL_SEED + 1000 + i`
  - `run_reference(out_dir) -> dict`: 기준 방으로 그림 04b, 05b, 06b, 07b, 08, 09를 저장하고, 요약에 쓸 값을 돌려준다.
    - `R_ref["validation"] = {"median_resid_los_db", "median_resid_nlos_db"}`
    - `R_ref["factors"] = [(단계 이름, cov_fixed, cov_servo, cov_butler), ...]`
    - `R_ref["mmwave"] = {(f, n): (빔포밍, 고정)}`
    - `R_ref["tx_sweep"]`
    - `R_ref["rate"] = {"off": 평균 Mbps, "on": 평균 Mbps}`

- [ ] **Step 1: 실패하는 테스트**

```python
def test_ci95_basic_and_single_value():                # Review Focus 5
    m, lo, hi = er.ci95([1.0, 2.0, 3.0])
    assert m == 2.0 and lo < 2.0 < hi
    assert er.ci95([0.7]) == (0.7, 0.7, 0.7)

def test_verdict_three_states():
    assert er.verdict(0.91, 0.95, 0.9) == "✅ 통과"
    assert er.verdict(0.80, 0.85, 0.9) == "❌ 미달"
    assert er.verdict(0.88, 0.93, 0.9) == "⚠️ 경계"
    assert er.verdict(0.2, 0.3, 0.7, higher_is_better=False) == "✅ 통과"

def test_metrics_exclude_inside_points():               # Review Focus 1
    m = er.evaluate_layout(rooms.reference_room(), seed=0, res=0.5, closed_loop=False)
    assert all(0.0 <= m[k] <= 1.0 for k in m if k.startswith(("cov_", "acc_", "oracle_match_")))
    assert m["cov_butler_oracle"] >= m["cov_butler_rssi"] - 1e-12

def test_monte_carlo_keys_consistent():
    mc = er.run_monte_carlo(n_layouts=2)
    assert all(len(v) == 2 for v in mc.values())
```

- [ ] **Step 2: 실패 확인 → Step 3: 지표와 몬테카를로 구현 → Step 4: 통과 확인** — Run: `.venv/bin/python -m pytest tests/test_experiments.py -v`

- [ ] **Step 5: 그림 구현** (`run_reference`)

- **04b:** 기준 방의 3방식 오라클 커버리지 지도
  - 상자는 재질별 색, 상자 안 격자점은 회색, 반사면은 굵은 선으로 그린다.
  - −60 dBm 등고선을 그린다.
- **05b:** RSSI와 빔 스윕의 판정 지도. 오판정은 두 종류로 표시한다: "존 틀림"(×)과 "빔 틀림, 즉 오라클과 다름"(○).
- **06b:** 폐루프 4방식의 수신 전력과 PHY 속도 시계열. 사람이 LOS를 가린 구간(`blocked`)은 회색 띠로 표시한다.
- **07b:** 28 GHz, N = 4~64. 같은 기준 방에서 `RealChannel(freq=28e9)`을 쓰고, 빔마다 경로 이득을 직접 계산하며, 오라클 빔을 고른다.
- **08:** 격자 0.5 m, 기준 방과 무작위 배치 20개
  - 0 dBi 실효 경로손실(확산 포함, 비간섭)을 산점도로 그린다. LOS 경로 손실이 3 dB를 넘으면 NLOS로 색을 구분한다.
  - 3GPP TR 38.901 표 7.4.1-1 InH-Office 곡선을 겹친다 (d는 2D 거리로 쓰고 한계로 명시):
    - LOS: `32.4 + 17.3·log10(d) + 20·log10(fc)`
    - NLOS: `max(LOS, 38.3·log10(d) + 17.30 + 24.9·log10(fc))`
  - ITU-R P.1238 사무실 곡선 `20·log10(f_MHz) + N·log10(d) − 28`도 겹친다. N은 P.1238 표 2에서 가장 가까운 주파수 행을 쓰고, 행과 개정판을 주석에 적는다.
  - d ≥ 2 m에서 LOS 점과 InH LOS, NLOS 점과 InH NLOS의 잔차 중앙값을 반환한다.
- **09:** 단계별 요인 막대 (fixed, servo, butler의 오라클 커버리지). 단계는 다음과 같다.
  1. 이상 (n=2.5)
  2. 자유공간 LOS (n=2): 빈 방, 반사·확산 끔
  3. + 장애물
  4. + 벽 반사
  5. + 확산 산란
  6. + 사용자 몸 (방향 무작위): facing ~ U(−180°, 180°), 격자점마다 seed 고정
  - 오른쪽에 간섭 off/on 평균 PHY 속도를 함께 둔다.
- **송신 전력 민감도 (`tx_sweep`):** 기준 방에서 −10 ~ +10 dB.

Run: `.venv/bin/python -c "import experiments_real as er; er.run_reference('results')"`
Expected: 그림 6장이 저장된다. 08의 잔차를 출력한다. 그림을 열어 장애물 위치와 음영이 맞는지 눈으로 확인한다.

- [ ] **Step 6: Commit** — `git commit -m "현실 채널 지표, 몬테카를로, 그림 04b~09"`

---

### Task 10: main.py 통합과 두 열 요약

**Files:**
- Modify: `main.py`, `README.md`

**Interfaces:**
- Consumes: `er.run_monte_carlo`, `er.run_reference`, `er.ci95`, `er.verdict`
- Produces: CLI 옵션 `python main.py [--ideal-only] [--layouts N]`, 새 `results/summary.md` 형식

- [ ] **Step 1: argparse와 실행 순서**

1. 기존 이상 실험 1~7을 순서와 rng 그대로 실행한다.
2. `--ideal-only`가 아니면 `er.run_reference(OUT)`와 `er.run_monte_carlo(args.layouts)`를 실행한다.
3. `write_summary()`를 실행한다.

`plt.rcParams` 설정과 `matplotlib.use("Agg")`는 argparse보다 위에 그대로 둔다.

- [ ] **Step 2: `write_summary` 확장**

**성공 기준 표:** 열은 `| 기준 | 이상 | 현실 (평균 [95% CI], N개 배치) | 판정 (현실 기준) |`로 한다.

| 기준 | 현실 열 | 판정 |
|---|---|---|
| S11 / 배열 이득 | "채널과 무관" | 이상 판정 그대로 |
| 커버 개선 | `improvement` | `verdict(…, 0.25)` |
| 존 정확도 A/B | `acc_rssi` / `acc_sweep` | 기준 0.9 |
| 모터 지연 | `lat_servo_max` | 0.7 s 이하 (`higher_is_better=False`) |
| 전자식 지연 | max(`lat_butler_max`, `lat_sweep_max`) | 0.05 s 이하 |

**`--ideal-only`일 때:** 현실 열과 판정을 빼고, 기존과 같은 3열 표를 만든다.

**새로 추가하는 절:**
- `### 현실 채널 — 빔 선택`: oracle_match, sel_loss
- `### 현실 채널 — 폐루프`: 방식별 outage, mean, PHY 속도의 CI
- `### 요인별 기여도`: 그림 09의 값
- `### 모델 검증`: 08의 잔차
- `## 모델 가정과 한계`: 2D 모델, 1차 반사만, 회절 없음, 낮은 가구는 무시, 장애물은 반사하지 않음, CSMA 대신 SINR 근사, InH 비교 시 2D 거리, 확산 성분은 몸 차단을 받지 않음
- `## 파라미터 출처`: `config.py` 현실 채널 절의 모든 값마다 한 줄씩, `| 파라미터 | 값 | 출처 |` 형식. 출처 문자열은 `config.py` 주석과 똑같이 쓰고, "검증 필요"가 남아 있으면 그대로 보인다.

**세부 결과:** 기존 "세부 결과" 절은 이상 결과로 그대로 유지한다.

- [ ] **Step 3: 실행과 시간 확인**

Run: `time .venv/bin/python main.py`
Expected: 3분 이내. `results/`에 그림 01~09(현실 그림은 b)와 summary.md가 생긴다.

3분을 넘으면 먼저 프로파일링한다 (`python -m cProfile -s cumtime main.py | head -30`). 그래도 넘으면 폐루프 몬테카를로만 배치 10개로 줄이고, 그 사실을 summary에 적는다.

Run: `.venv/bin/python main.py --ideal-only && diff <(grep '^| ' results/summary.md) <(grep '^| ' tests/data/ideal_baseline_summary.md)`
Expected: 차이 없음 (이상 표는 기존과 같다).

- [ ] **Step 4: README** — "현실 채널 모드" 절을 추가한다.
  - 무엇이 들어갔는지 (장애물, 반사, 확산, 몸, 간섭)
  - `--ideal-only`와 `--layouts`
  - 새 그림 목록
  - `pip install -r requirements-dev.txt && python -m pytest`
  - 파일 구성 표에 `channel.py`, `rooms.py`, `experiments_real.py`를 추가한다.

- [ ] **Step 5: Commit** — `git add main.py README.md results/ && git commit -m "main.py 현실 실험 통합, 이상·현실 두 열 요약"`

---

### Task 11: 출처 검증과 최종 회귀

**Files:**
- Modify: `config.py` (출처 주석), `results/summary.md` (재생성)

- [ ] **Step 1: 출처 검증**

`grep -n "검증 필요" config.py`로 나온 항목과 MATERIALS 표를 하나씩 확인한다.
- 원문(ITU, 3GPP, IEEE 문서 또는 논문)을 웹에서 찾아 값과 표·조항 번호를 대조한다.
- 확인되면 "(검증 필요)"를 지운다.
- 값이 다르면 원문 값으로 고치고, 그 변경을 보고서에 적는다.
- 끝내 확인할 수 없으면 "(검증 필요)"를 남겨서 summary 출처 표에 그대로 드러나게 한다. 지어내지 않는다.

- [ ] **Step 2: 값이 바뀌었으면 재실행**

Run: `.venv/bin/python -m pytest tests -v && .venv/bin/python main.py`
Expected: 전부 PASS. summary가 재생성된다.

- [ ] **Step 3: 전시·데모 회귀**

Run: `.venv/bin/python exhibit.py --snapshot "$SCRATCH/new_shots" && .venv/bin/python demo.py --save new_demo.gif --speed 4 && mv results/new_demo.gif "$SCRATCH/"`
그다음 Task 0의 `base_hashes.txt`와 해시를 비교한다 (파일 이름만 `base_`/`new_`로 바꿔서 비교).
Expected: 전부 같다. 다르면 이상 경로에서 rng 소비나 연산 순서가 바뀐 것이므로 원인을 찾아 고친다.

- [ ] **Step 4: Commit** — `git commit -m "현실 채널 파라미터 출처 검증, 결과 재생성"`
