"""시뮬레이션 전체 파라미터 (기획서 '확정 사양' 기준). 여기만 바꾸면 모든 실험에 반영된다."""
import numpy as np

C0 = 299_792_458.0

# ---------------- RF / 안테나 ----------------
FREQ = 5.8e9                    # 동작 주파수 [Hz]
N_ELEM = 4                      # 4x1 선형 배열
SPACING_WL = 0.5                # 소자 간격 [파장] (≈ 26 mm @ 5.8 GHz)
NULL_FILL_DB = -25.0            # 패턴 영점 채움 (피크 대비): 실내 다중경로/산란 반영
ELEM_COS_N = 1.5                # 패치 소자 패턴 모델: U(θ) = cos^n(θ), 지향성 2(n+1) ≈ 7 dBi

# 기판 (εr, 두께[m], tanδ) — 1차 FR-4, 최종 Rogers
SUBSTRATES = {
    "FR-4 1.6t":         dict(er=4.4,  h=1.6e-3,   tand=0.020),
    "RO4350B 0.762t":    dict(er=3.66, h=0.762e-3, tand=0.0037),
}
FINAL_SUBSTRATE = "RO4350B 0.762t"
BUTLER_LOSS_DB = 1.5            # 버틀러 + SP4T 삽입손실 (전자식에만 적용)
SPLITTER_LOSS_DB = 0.5          # 1:4 분배기 손실 (고정/기계식 배열)

# ---------------- 공간 / 채널 ----------------
ROOM_X = (-6.0, 6.0)            # 방 가로 [m]  (AP는 앞벽 중앙 (0,0)에 설치, +y 방향을 바라봄)
ROOM_Y = (0.5, 10.0)            # 방 세로 [m]
GRID_RES = 0.1                  # 커버리지 맵 격자 [m]
TX_POWER_DBM = 5.0              # 빔 안테나 송신 전력 (커버리지가 '부족한' 상황을 만들기 위한 값, 스윕으로 민감도 확인)
RX_GAIN_DBI = 0.0               # 사용자 단말 안테나
PL_EXP = 2.5                    # 실내 경로손실 지수
COVERAGE_TH_DBM = -60.0         # 커버리지 판정 기준 (성공 기준: −60 dBm)

# ---------------- 위치 추적 (ESP32 RSSI) ----------------
ANCHORS = np.array([[-6.0, 5.0],   # 앵커 1: 왼쪽 벽
                    [ 6.0, 5.0],   # 앵커 2: 오른쪽 벽
                    [ 0.0, 10.0]]) # 앵커 3: 뒷벽
TAG_TX_DBM = 8.0                # 태그 송신 전력 (2.4 GHz WiFi 비콘)
TAG_FREQ = 2.44e9
TAG_PL_EXP = 2.2
SHADOW_SIGMA_DB = 4.0           # 정적 섀도잉 (위치마다 고정, 공간 상관)
SHADOW_CORR_M = 1.5             # 섀도잉 상관 거리
FADING_SIGMA_DB = 3.0           # 샘플마다 바뀌는 페이딩/잡음
RSSI_WINDOW = 5                 # 이동평균 샘플 수
CALIB_SAMPLES_PER_ZONE = 150    # 캘리브레이션(핑거프린트) 수집 포인트 수
KNN_K = 7

# 빔 스윕 (방식 B): 버틀러 4빔을 차례로 송신 → 사용자 단말이 빔별 수신 세기 측정 → 최강 빔 선택
SWEEP_SAMPLES = 4               # 빔당 측정 샘플 수
SWEEP_DWELL_S = 0.005           # 빔당 체류 시간 (4빔 → 스윕 1회 20 ms, 100 ms 주기 중 20% 오버헤드)
BEAM_SHADOW_SIGMA_DB = 2.0      # 빔마다 다른 다중경로로 생기는 정적 편차

# 4-존 = AP 기준 방위각 섹터. 경계는 인접 버틀러 빔의 교차점(0°, ±30°)
ZONE_EDGES_DEG = [-90.0, -30.0, 0.0, 30.0, 90.0]

# ---------------- 빔 전환 ----------------
SCAN_PERIOD_S = 0.1             # RSSI 수집 주기 (10 Hz)
HOST_LATENCY_S = 0.005          # 존 판별 → 명령 전달
SERVO_SPEED_DPS = 60.0 / 0.20   # MG996R: 0.17 s/60°(무부하) → 부하 감안 0.20 s/60°
SERVO_DEADTIME_S = 0.020        # PWM 주기(50 Hz) 대기
SERVO_SETTLE_S = 0.080          # 정지 후 진동 안정화
SERVO_LIMIT_DEG = 90.0
SWITCH_TIME_S = 1e-6            # SP4T 스위칭 (수 µs 이하)

# ---------------- 28 GHz 확장 ----------------
FREQ_MMWAVE = 28e9

RNG_SEED = 7

# ---------------- 현실 채널 ----------------
# 재질 전기 특성. ITU-R P.2040은 개정판마다 표 3 값이 다를 수 있다. 아래는 P.2040-3 값.
MATERIALS = {            # 출처: ITU-R P.2040-3 (2023), Table 3, 식 (57)·(58) (εr' = a·f^b, σ = c·f^d, f [GHz]) — MathWorks buildingMaterialPermittivity 문서의 Table 3 재현본으로 대조 (ITU 원문 PDF는 열지 못함)
    "concrete":     (5.24, 0.0, 0.0462, 0.7822),
    "plasterboard": (2.73, 0.0, 0.0085, 0.9395),
    "wood":         (1.99, 0.0, 0.0047, 1.0718),
    "glass":        (6.31, 0.0, 0.0036, 1.3394),
    "metal":        (1.0,  0.0, 1e7,    0.0),
}
WALLS = {"left": ("concrete", 0.20), "right": ("concrete", 0.20), "back": ("concrete", 0.20)}  # 경계벽 (반사면)
REF_BOXES = [  # (x0, y0, x1, y1, 재질) — 가상 사무실 기준 방 (설계자 결정)
    (-2.7, 4.3, -2.3, 4.7, "concrete"),   # 기둥
    ( 2.8, 6.3,  3.2, 6.7, "concrete"),   # 기둥
    (-6.0, 7.0, -2.5, 7.012, "glass"),    # 유리 칸막이 12 mm
    ( 4.4, 2.5,  5.0, 3.7, "metal"),      # 캐비닛
    (-5.0, 2.0, -4.4, 3.2, "metal"),      # 캐비닛
    (-1.0, 8.8,  1.0, 9.2, "wood"),       # 책장
]
REAL_PL_EXP = 2.0          # 출처: 자유공간 (Friis). 잡동사니 손실은 장애물·반사·몸 차단으로 명시
REAL_NULL_FILL_DB = -40.0  # 패턴 영점 바닥 (확산 산란은 DIFFUSE_LOSS_DB로 따로 더함, 설계자 결정)
N_LAYOUTS = 20                  # 몬테카를로 무작위 배치 수
REAL_SEED = 2026
LAYOUT_AP_CLEARANCE_M = 1.0     # AP 1 m 이내에는 장애물 없음 (설계자 결정)
LAYOUT_ANCHOR_CLEARANCE_M = 0.5 # 앵커를 막지 않음
LAYOUT_WALL_MARGIN_M = 0.0      # 상자가 벽에 붙어도 됨
DIFFUSE_LOSS_DB = 15.0          # 확산 산란 세기 (정반사 대비). 모델 근거: Degli-Esposti et al., "Measurement and modelling of scattering from buildings", IEEE TAP 55(1), pp.143-153, 2007 (검증 필요: 15 dB라는 수치는 논문에서 확인하지 못한 가정)
DIFFUSE_N_WAVES = 16            # 확산장을 만드는 평면파 수 (레일리 근사)
BODY_LOSS_DB = 15.0             # 사람 몸 차단 손실. 근거: 5 GHz 사무실 측정에서 사람이 직접 경로를 평균 10~15 dB 감쇠 (Ericsson 측정, arXiv:1607.00226 재인용) (검증 필요: 1차 문헌 미확인)
SELF_BODY_HALF_ANGLE_DEG = 60.0 # 진행 방향 뒤쪽 ±60° 안에서 오는 파는 사용자 몸에 가려짐 (설계자 결정)
PERSON_RADIUS_M = 0.2           # 사람 몸 = 지름 0.4 m 원
CROWD_N = 2                     # 지나가는 다른 사람 수
CROWD_SPEED = 1.2               # [m/s] 보행 속도
BW_HZ = 20e6                    # 채널 대역폭
RX_NF_DB = 7.0                  # 수신기 잡음지수 (가정: 출처 없음. 표준 감도 표는 NF 10 dB를 가정)
INTERF_POS = (9.0, 5.0)         # 옆방(오른쪽 벽 너머) 같은 채널 AP (설계자 결정)
INTERF_EIRP_DBM = 17.0          # 간섭원 EIRP (가정: 일반 AP 수준. 국내 기준 10 mW/MHz는 KC 시험성적서 재인용으로만 확인, 법령 원문 미확인)
INTERF_DUTY = 0.3               # 간섭원 점유율
MCS_SENS_DBM = [-82, -79, -77, -74, -70, -66, -65, -64, -59]   # 출처: IEEE Std 802.11-2020 Table 21-25 (VHT 최소 수신 감도, 20 MHz) — MathWorks 802.11ac 감도 시험 예제로 대조
MCS_RATE_MBPS = [6.5, 13, 19.5, 26, 39, 52, 58.5, 65, 78]      # 출처: IEEE 802.11ac VHT MCS 표, 20 MHz 1SS 800 ns GI (MCS9는 20 MHz 미허용) (검증 필요: MCS0~1만 대조)
MCS_REF_NOISE_DBM = -91.0       # 표준 감도 값의 가정: −174 + 10·log10(20 MHz) + NF 10 dB → 필요 SINR = 감도 − (−91)
REAL_RSSI_RESIDUAL_SHADOW_DB = 2.0  # 모델링 안 된 잡동사니에 의한 남은 섀도잉 (설계자 결정)
REAL_SWEEP_NOISE_DB = 1.0       # 빔 스윕 수신 세기 측정 잡음 (페이딩은 경로 합성으로 따로 생김)
RSSI_DROP_PROB = 0.10           # ESP32 비콘 샘플 손실률 (가정: 출처 없음, 실측으로 교체 권장)
SERVO_ERR_DEG = 2.0             # MG996R 위치 오차·불감대 (가정: 출처 없음, 실측으로 교체 권장)
P1238_OFFICE_N = 31             # ITU-R P.1238 사무실 거리 전력 손실 계수 N. 출처: P.1238-3 Table 2, 5.2 GHz 사무실 행 (5.8 GHz 행은 ITU 원문에서 찾지 못함)
