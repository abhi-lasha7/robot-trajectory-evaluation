# Robot Path-Tracking Simulation & Evaluation Pipeline

A Python project that simulates a 2D differential-drive robot following a planned path
under sensor noise, actuator noise and random disturbances, then validates the logged
data and evaluates tracking performance.

> **Scope note:** This is a simplified kinematic simulation written in Python/NumPy.
> It is **not** a physics engine (MuJoCo / Isaac Sim) and does not use ROS 2 or a physical robot.
> All data is simulated.

## What it does
1. **Simulates** a unicycle-model robot with a proportional heading controller and lookahead path following.
2. **Injects realistic imperfections:** sensor noise, actuator noise, and a one-off heading disturbance (slip).
3. **Logs** every time step (position, heading, cross-track error) to CSV.
4. **Validates data:** missing values, duplicate rows, non-monotonic timestamps, implausible positions.
5. **Evaluates** each run: cross-track RMSE, max deviation, completion time, goal reached, success/failure + reason.
6. **Analyses** how performance degrades as noise increases (50 runs across 5 noise levels).

## Run it
```bash
pip install -r requirements.txt
python robot_eval.py          # add --show to display plots
pytest                        # unit tests
```

## Outputs (`outputs/`)
| File | Content |
|---|---|
| `trajectory_logs.csv` | step-level logs for all runs |
| `run_results.csv` | per-run metrics and failure reason |
| `summary_by_noise.csv` | success rate / RMSE grouped by noise level |
| `trajectory_comparison.png` | planned vs actual paths |
| `noise_vs_performance.png` | success rate and RMSE vs noise |
| `error_over_time.png` | cross-track error over time |

## Success criteria (configurable in `Config`)
A run succeeds if the robot reaches the goal (within 0.15 m) before timeout, with cross-track RMSE < 0.07 m
and max deviation < 0.25 m. These thresholds are example values for this project, not industry standards.

## Example results (seed 42)
Success rate falls from 100% at low noise to 20% at the highest noise level, with
the dominant failure reason being high tracking RMSE.

## Limitations / next steps
- Kinematic model only (no dynamics, friction, or collisions).
- Next: port the same evaluation to ROS 2 (record a rosbag, replay and evaluate) and to MuJoCo/Isaac Sim.
