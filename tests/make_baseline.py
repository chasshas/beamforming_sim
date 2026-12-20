"""이상 모드 기준값 생성 (현실 채널 작업 전 코드로 한 번 실행해 tests/data/baseline.npz에 저장).

    python tests/make_baseline.py
"""
import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

import config as cfg      # noqa: E402
import environment as env  # noqa: E402
import steering as st      # noqa: E402


def compute():
    rng = np.random.default_rng(cfg.RNG_SEED)
    system = st.BeamSystem()
    out = {}
    _, _, X, Y = env.room_grid()
    for m in st.MODES:
        out[f"cov_{m}"] = system.coverage_map(m, X, Y)
    field = env.RssiField(rng)
    clf = env.ZoneClassifier().fit(field, rng)
    sweep = st.BeamSweep(system, rng)
    _, _, X2, Y2 = env.room_grid(0.2)
    out["pz_rssi"] = env.RssiLocator(field, clf).predict_static(X2.ravel(), Y2.ravel())
    out["pz_sweep"] = sweep.predict_static(X2.ravel(), Y2.ravel())
    res = st.simulate_closed_loop(system, env.RssiLocator(field, clf))
    sw = st.simulate_closed_loop(system, sweep)
    for m in st.MODES:
        out[f"loop_rssi_{m}"] = res["rx"][m]
    out["loop_sweep_butler"] = sw["rx"]["butler"]
    out["loop_rssi_est"] = res["est_zone"]
    out["loop_sweep_est"] = sw["est_zone"]
    out["loop_rssi_servo_angle"] = res["servo_angle"]
    return out


if __name__ == "__main__":
    path = os.path.join(ROOT, "tests", "data", "baseline.npz")
    np.savez_compressed(path, **compute())
    print("저장:", path)
