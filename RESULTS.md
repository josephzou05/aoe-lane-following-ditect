# First-run validation

| Check | Result |
|---|---:|
| Source run | E1-1022-01 |
| SQLite integrity | Pass |
| Recorded drive commands | 8,795 |
| Recorded odometry messages | 8,646 |
| Camera timestamps | 5,270 |
| Frames meeting the 50 ms alignment rule | 5,185 (98.4%) |
| Finite exported telemetry values | Pass |
| Video-backed LeRobot export | Pending |
| GPU training and checkpoint reload | Pending |
| Closed-loop track evaluation | Pending |

The audit keeps signed speed commands, including reverse commands. Frame timestamps are checked against the closest preceding steering command and odometry measurement and the first command at or after the frame. The audit verifies telemetry alignment. Inspect decoded camera frames before interpreting model results.


## Training run

| Metric | Value |
|---|---:|
| Steering MAE (rad) | 0.0326 |
| Steering RMSE (rad) | 0.0416 |
| Speed MAE (m/s) | 0.0567 |
| Speed RMSE (m/s) | 0.0732 |
| Steering within ±0.05 rad | 92% |
| Speed within ±0.10 m/s | 94% |
| Both within tolerance | 88% |


## Reproduce actual model measurements

To reproduce: use its saved `pretrained_model` directory and the original run-grouped split:

```bash
.venv/bin/python evaluate_checkpoint.py data-full \
  /absolute/path/to/pretrained_model \
  --output outputs/full-heldout-metrics.json
```
