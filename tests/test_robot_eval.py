import numpy as np
import pandas as pd
from robot_eval import Config, make_path, simulate_run, validate_log, evaluate_run, cross_track_error


def test_cross_track_error_zero_on_path():
    path = make_path()
    assert cross_track_error(path[10], path) < 1e-9


def test_noise_free_run_succeeds():
    cfg, path = Config(), make_path()
    log = simulate_run(1, 0.0, path, cfg, np.random.default_rng(0))
    assert evaluate_run(log, path, cfg)["success"]


def test_validation_detects_problems():
    df = pd.DataFrame({"run_id": [1, 1], "noise": [0, 0], "t": [0.1, 0.0],
                       "x": [0, np.nan], "y": [0, 0], "theta": [0, 0], "cte": [0, 0]})
    issues = validate_log(df)
    assert any("missing" in i for i in issues)
    assert any("not increasing" in i for i in issues)
