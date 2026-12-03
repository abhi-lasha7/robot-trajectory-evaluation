"""
Robot Path-Tracking Simulation & Evaluation Pipeline
----------------------------------------------------
A small 2D simulation of a differential-drive robot following a planned path
with a proportional heading controller, under sensor noise, actuator noise and
a random disturbance (e.g. wheel slip). Logs every run, validates the logs,
computes evaluation metrics and writes reports + plots.

NOTE: This is a simplified kinematic simulation written in Python/NumPy.
It is NOT a physics engine (MuJoCo / Isaac Sim) and uses no ROS 2 or real robot.
"""
import argparse
from dataclasses import dataclass
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd

# ---------------------------------------------------------------- config
@dataclass
class Config:
    dt: float = 0.05              # simulation time step (s)
    max_time: float = 40.0        # timeout (s)
    v_max: float = 0.8            # max linear speed (m/s)
    k_heading: float = 2.5        # proportional heading gain
    lookahead_idx: int = 12       # lookahead along the dense path
    goal_tol: float = 0.15        # goal reached distance (m)
    rmse_threshold: float = 0.07  # success: cross-track RMSE below this (m)
    max_error_threshold: float = 0.25  # success: worst deviation below this (m)
    noise_levels: tuple = (0.0, 0.05, 0.10, 0.20, 0.30)  # sensor/actuator noise sigma
    runs_per_level: int = 10
    seed: int = 42


def make_path(n: int = 400) -> np.ndarray:
    """Planned reference path: a smooth sine-shaped route, shape (n, 2)."""
    x = np.linspace(0, 10, n)
    y = 2.0 * np.sin(0.8 * x)
    return np.column_stack([x, y])


def wrap_angle(a: float) -> float:
    return (a + np.pi) % (2 * np.pi) - np.pi


def cross_track_error(pos: np.ndarray, path: np.ndarray) -> float:
    """Distance from the robot position to the nearest point on the planned path."""
    return float(np.min(np.linalg.norm(path - pos, axis=1)))


# ------------------------------------------------------------ simulation
def simulate_run(run_id: int, noise: float, path: np.ndarray, cfg: Config,
                 rng: np.random.Generator) -> pd.DataFrame:
    """Simulate one run and return its step-by-step log."""
    x, y = path[0]
    theta = np.arctan2(*(path[1] - path[0])[::-1])
    goal = path[-1]
    disturb_step = int(rng.integers(100, 300)) if noise > 0 else -1
    rows = []
    steps = int(cfg.max_time / cfg.dt)

    for k in range(steps):
        t = k * cfg.dt
        # noisy sensing of own pose
        ox = x + rng.normal(0, noise)
        oy = y + rng.normal(0, noise)
        oth = theta + rng.normal(0, noise * 0.5)

        # controller: head towards a lookahead point on the path
        nearest = int(np.argmin(np.linalg.norm(path - np.array([ox, oy]), axis=1)))
        target = path[min(nearest + cfg.lookahead_idx, len(path) - 1)]
        err = wrap_angle(np.arctan2(target[1] - oy, target[0] - ox) - oth)
        w = float(np.clip(cfg.k_heading * err, -2.0, 2.0))
        v = cfg.v_max * max(0.15, np.cos(err))

        # noisy actuation
        v *= 1 + rng.normal(0, noise)
        w += rng.normal(0, noise * 2)

        # one-off disturbance (simulated slip)
        if k == disturb_step:
            theta += rng.choice([-1, 1]) * rng.uniform(0.3, 0.8)

        # unicycle kinematics
        x += v * np.cos(theta) * cfg.dt
        y += v * np.sin(theta) * cfg.dt
        theta = wrap_angle(theta + w * cfg.dt)

        cte = cross_track_error(np.array([x, y]), path)
        rows.append((run_id, noise, t, x, y, theta, cte))

        if np.linalg.norm(np.array([x, y]) - goal) < cfg.goal_tol:
            break

    return pd.DataFrame(rows, columns=["run_id", "noise", "t", "x", "y", "theta", "cte"])


# ------------------------------------------------------------ validation
def validate_log(df: pd.DataFrame) -> list:
    """Basic data-quality checks. Returns a list of issue descriptions."""
    issues = []
    if df.isnull().any().any():
        issues.append("missing values found")
    if df.duplicated(subset=["run_id", "t"]).any():
        issues.append("duplicate (run_id, t) rows")
    for rid, g in df.groupby("run_id"):
        if not g["t"].is_monotonic_increasing:
            issues.append(f"run {rid}: timestamps not increasing")
    if (df[["x", "y"]].abs() > 100).any().any():
        issues.append("position outside plausible range")
    if (df["cte"] < 0).any():
        issues.append("negative cross-track error")
    return issues


# --------------------------------------------------------------- metrics
def evaluate_run(g: pd.DataFrame, path: np.ndarray, cfg: Config) -> dict:
    final = g.iloc[-1]
    dist_goal = float(np.linalg.norm(np.array([final.x, final.y]) - path[-1]))
    reached = dist_goal < cfg.goal_tol
    rmse = float(np.sqrt(np.mean(g["cte"] ** 2)))
    max_err = float(g["cte"].max())

    if not reached:
        reason = "timeout / goal not reached"
    elif rmse >= cfg.rmse_threshold:
        reason = "high tracking RMSE"
    elif max_err >= cfg.max_error_threshold:
        reason = "large deviation"
    else:
        reason = "none"

    return {
        "run_id": int(g["run_id"].iloc[0]),
        "noise": float(g["noise"].iloc[0]),
        "reached_goal": reached,
        "completion_time_s": float(final.t),
        "rmse_m": rmse,
        "max_error_m": max_err,
        "success": reason == "none",
        "failure_reason": reason,
    }


# ------------------------------------------------------------------ main
def main(out_dir: str = "outputs", show: bool = False):
    if not show:
        matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    cfg = Config()
    out = Path(out_dir)
    out.mkdir(exist_ok=True)
    rng = np.random.default_rng(cfg.seed)
    path = make_path()

    logs, results, run_id = [], [], 0
    for noise in cfg.noise_levels:
        for _ in range(cfg.runs_per_level):
            run_id += 1
            log = simulate_run(run_id, noise, path, cfg, rng)
            logs.append(log)
    data = pd.concat(logs, ignore_index=True)

    issues = validate_log(data)
    print("Data validation:", "PASSED" if not issues else issues)
    if issues:
        raise SystemExit("Fix data issues before evaluation.")

    results = pd.DataFrame([evaluate_run(g, path, cfg) for _, g in data.groupby("run_id")])
    summary = results.groupby("noise").agg(
        runs=("run_id", "count"),
        success_rate_pct=("success", lambda s: 100 * s.mean()),
        mean_rmse_m=("rmse_m", "mean"),
        mean_max_error_m=("max_error_m", "mean"),
        mean_time_s=("completion_time_s", "mean"),
    ).round(4)

    data.to_csv(out / "trajectory_logs.csv", index=False)
    results.to_csv(out / "run_results.csv", index=False)
    summary.to_csv(out / "summary_by_noise.csv")

    print("\n=== OVERALL ===")
    print(f"Total runs: {len(results)}")
    print(f"Overall success rate: {100 * results['success'].mean():.1f}%")
    print(f"Mean RMSE: {results['rmse_m'].mean():.4f} m")
    print("\n=== BY NOISE LEVEL ===")
    print(summary.to_string())
    print("\n=== FAILURE REASONS ===")
    print(results["failure_reason"].value_counts().to_string())

    # Plot 1: planned vs actual for one run per noise level
    fig, ax = plt.subplots(figsize=(10, 5))
    ax.plot(path[:, 0], path[:, 1], "k--", lw=2, label="Planned path")
    for noise in cfg.noise_levels:
        rid = int(results[results.noise == noise].iloc[0].run_id)
        g = data[data.run_id == rid]
        ax.plot(g.x, g.y, alpha=0.8, label=f"Actual (noise={noise})")
    ax.set_xlabel("x (m)"); ax.set_ylabel("y (m)")
    ax.set_title("Planned vs simulated actual trajectory"); ax.legend(); ax.grid(True)
    fig.tight_layout(); fig.savefig(out / "trajectory_comparison.png", dpi=150)

    # Plot 2: success rate and RMSE vs noise
    fig, ax1 = plt.subplots(figsize=(8, 4.5))
    ax1.bar(summary.index.astype(str), summary["success_rate_pct"], color="tab:blue", alpha=0.7)
    ax1.set_xlabel("Noise level (sigma)"); ax1.set_ylabel("Success rate (%)")
    ax1.set_ylim(0, 105)
    ax2 = ax1.twinx()
    ax2.plot(summary.index.astype(str), summary["mean_rmse_m"], "ro-")
    ax2.set_ylabel("Mean RMSE (m)", color="red")
    ax1.set_title("Effect of noise on task success and tracking error")
    fig.tight_layout(); fig.savefig(out / "noise_vs_performance.png", dpi=150)

    # Plot 3: cross-track error over time for a few runs
    fig, ax = plt.subplots(figsize=(9, 4.5))
    for noise in cfg.noise_levels:
        rid = int(results[results.noise == noise].iloc[0].run_id)
        g = data[data.run_id == rid]
        ax.plot(g.t, g.cte, label=f"noise={noise}")
    ax.axhline(cfg.max_error_threshold, color="r", ls="--", label="max-error threshold")
    ax.set_xlabel("time (s)"); ax.set_ylabel("cross-track error (m)")
    ax.set_title("Cross-track error over time"); ax.legend(); ax.grid(True)
    fig.tight_layout(); fig.savefig(out / "error_over_time.png", dpi=150)

    if show:
        plt.show()
    return results, summary


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--show", action="store_true", help="display plots interactively")
    ap.add_argument("--out", default="outputs")
    args = ap.parse_args()
    main(args.out, args.show)
