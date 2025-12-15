RMSE Summary for Localization Experiments

| Environment     | Noisy Pos RMSE (m) | KF Pos RMSE (m) | PF Pos RMSE (m) | KF Improvement (%) | PF Improvement (%) |
| --------------- | -----------------: | --------------: | --------------: | -----------------: | -----------------: |
| doorway         |             0.1592 |          0.0682 |          0.0773 |               57.1 |               51.4 |
| square_obstacle |             0.1418 |          0.0716 |          0.0828 |               49.5 |               41.6 |
| t_hallway       |             0.1577 |          0.0673 |          0.0770 |               57.3 |               51.2 |
| table           |             0.1394 |          0.0738 |          0.0898 |               47.0 |               35.6 |

Notes:

- RMSE values are position RMSE (meters) computed over the full trajectory.
- Improvements are relative reductions in RMSE compared to noisy measurements.
