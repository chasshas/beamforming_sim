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
PL_EXP = 2.5                    # 실내 경로손실 지수 ("legacy" 모델과 전시 체험 장면에서 사용)
COVERAGE_TH_DBM = -60.0         # 커버리지 판정 기준 (성공 기준: −60 dBm)

# 5.8 GHz 데이터 링크 채널 모델 (environment.CHANNEL_MODELS 참고)
#   "legacy"          : 이전 버전. 로그거리 n = PL_EXP, 섀도잉 없음
#   "itu_office_los"  : ITU-R P.1238-12 사이트 일반 모델, 사무실 LoS (σ 3.76 dB)
#   "itu_office_nlos" : ITU-R P.1238-12 사이트 일반 모델, 사무실 NLoS (σ 5.04 dB)
#   "3gpp_inh_los"    : 3GPP TR 38.901 InH-Office LOS (σ 3 dB, 상관 거리 10 m)
#   "3gpp_inh_nlos"   : 3GPP TR 38.901 InH-Office NLOS (σ 8.03 dB, 상관 거리 6 m)
CHANNEL_MODEL = "3gpp_inh_los"  # AP가 앞벽에서 방 전체를 직접 보는 구조이므로 LOS가 기본
SHADOW_SCALE = 1.0              # 섀도잉 σ 배율 (민감도 분석용, 0이면 섀도잉 없음)
# 빔별 다중경로 편차(BEAM_SHADOW_SIGMA_DB)를 실제 채널로 볼지 여부.
# True: 빔마다 실제 수신 세기가 다르고, 최적 빔(오라클)도 그 차이를 반영. 빔 스윕은 그 실제 값을 잡음과 함께 측정.
# False: 이전 버전처럼 빔 스윕의 측정 오차로만 취급.
BEAM_DEV_IS_REAL = True

# ---------------- 몬테카를로 / 재현성 ----------------
MC_RUNS = 200                   # 존 판별·커버리지 평가 환경 수 (환경 = 섀도잉 지도 + 캘리브레이션 1세트)
MC_LOOP_RUNS = 100              # 폐루프 평가 환경 수 (환경마다 무작위 이동 경로)
SENS_RUNS = 40                  # 민감도 분석에서 설정 하나당 환경 수
MC_GRID_RES = 0.2               # 몬테카를로 평가 격자 [m]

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

RNG_SEED = 7                    # 환경 i의 난수 = np.random.default_rng([RNG_SEED, i])
