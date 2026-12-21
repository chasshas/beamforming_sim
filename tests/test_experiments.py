import numpy as np

import experiments_real as er
import rooms


def test_ci95_basic_and_single_value():                # Review Focus 5
    m, lo, hi = er.ci95([1.0, 2.0, 3.0])
    assert m == 2.0 and lo < 2.0 < hi
    assert er.ci95([0.7]) == (0.7, 0.7, 0.7)


def test_ci95_ignores_nan():
    m, lo, hi = er.ci95([1.0, np.nan, 3.0])
    assert m == 2.0 and np.isfinite(lo)


def test_verdict_three_states():
    assert er.verdict(0.91, 0.95, 0.9) == "✅ 통과"
    assert er.verdict(0.80, 0.85, 0.9) == "❌ 미달"
    assert er.verdict(0.88, 0.93, 0.9) == "⚠️ 경계"
    assert er.verdict(0.2, 0.3, 0.7, higher_is_better=False) == "✅ 통과"


def test_metrics_exclude_inside_points():               # Review Focus 1
    m = er.evaluate_layout(rooms.reference_room(), seed=0, res=0.5, closed_loop=False)
    assert all(0.0 <= m[k] <= 1.0 for k in m if k.startswith(("cov_", "acc_", "oracle_match_")))
    assert m["cov_butler_oracle"] >= m["cov_butler_rssi"] - 1e-12
    assert m["cov_butler_oracle"] >= m["cov_butler_sweep"] - 1e-12


def test_masked_fraction_excludes_nan():
    assert er.frac_ge(np.array([-50.0, np.nan, -70.0]), -60.0) == 0.5


def test_monte_carlo_keys_consistent():
    mc = er.run_monte_carlo(n_layouts=2, closed_loop=False)
    assert mc and all(len(v) == 2 for v in mc.values())


def test_improvement_is_nan_when_fixed_coverage_zero():
    # 송신 전력을 크게 낮추면 고정 빔 커버 면적이 0이 될 수 있다: 몬테카를로가 멈추면 안 된다
    assert np.isnan(er.improvement({"cov_fixed": 0.0, "cov_servo_rssi": 0.1,
                                    "cov_butler_rssi": 0.2, "cov_butler_sweep": 0.3}))
    assert np.isclose(er.improvement({"cov_fixed": 0.4, "cov_servo_rssi": 0.6,
                                      "cov_butler_rssi": 0.8, "cov_butler_sweep": 0.9}), 0.5)


def test_rank_note_reports_position_in_distribution():
    assert er.rank_note(0.45, [0.2, 0.3, 0.35, 0.4]) == "무작위 배치 4개 모두보다 높음 (범위 20.0%~40.0%)"
    assert er.rank_note(0.32, [0.2, 0.3, 0.35, 0.4]) == "무작위 배치 4개 중 2개보다 높음 (범위 20.0%~40.0%)"
