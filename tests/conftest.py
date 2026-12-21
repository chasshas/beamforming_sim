import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np  # noqa: E402

BASE = np.load(os.path.join(os.path.dirname(os.path.abspath(__file__)), "data", "baseline.npz"))

import pytest  # noqa: E402


@pytest.fixture
def ideal_setup():
    """make_baseline.py와 같은 순서로 rng를 소비한 이상 모드 구성."""
    import config as cfg
    import environment as env
    import steering as st
    rng = np.random.default_rng(cfg.RNG_SEED)
    system = st.BeamSystem()
    field = env.RssiField(rng)
    clf = env.ZoneClassifier().fit(field, rng)
    sweep = st.BeamSweep(system, rng)
    _, _, X2, Y2 = env.room_grid(0.2)
    env.RssiLocator(field, clf).predict_static(X2.ravel(), Y2.ravel())
    sweep.predict_static(X2.ravel(), Y2.ravel())
    return system, field, clf, sweep
