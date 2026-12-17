# EKF vs Particle Filter Localization in PyBullet

Final project for EECS 465 / ROB 422 (Introduction to Algorithmic Robotics), University of Michigan, Fall 2025.

**Team:** William Hasey, Isaac Heitmann

This project compares an extended Kalman filter (EKF) and a particle filter (PF) for estimating a PR2 robot's planar pose (x, y, theta) from noisy position measurements. Each test plans or builds a path through a PyBullet environment, adds simulated sensor noise, runs both filters, and scores each filter by its RMSE against the true path.

The full paper is in [`report/EKF_vs_Particle_Filter_Localization.pdf`](report/EKF_vs_Particle_Filter_Localization.pdf).

## Results

Improvement is the drop in position RMSE compared with the raw noisy measurements.

Figures from the final report:

| Scenario | EKF improvement | PF improvement |
|---|---:|---:|
| Doorway (A* path) | 57.0% | 48.2% |
| Square obstacle (A* path) | 49.5% | 39.8% |
| Zig-zag, heavy noise | 55.1% | 73.7% |

The EKF reduced error by 49.5% to 57.3% in every scenario. The particle filter matched or trailed it in most scenarios but pulled far ahead on the zig-zag path with heavy, outlier-prone noise, where it cut position RMSE from 0.943 m to 0.248 m. The particle filter's likelihood weighting ignores large outliers, while outliers pull the EKF's least-squares update off course.

## Files

| File | Purpose |
|---|---|
| `getPath.py` | A* planner over (x, y, theta) with 8-connected moves, a 0.1 m grid, and pi/4 heading steps; noisy measurement model |
| `run_planner.py` | Plans and visualizes A* paths in each environment |
| `filters.py` | Extended Kalman filter and particle filter over SE(2) |
| `run_filters.py` | Runs both filters on a path, computes RMSE, and plots comparisons and error over time |
| `demo.py` | Runs all 7 test scenarios and writes figures and an RMSE summary |
| `t_hallway_run.py`, `test_filters_on_t_hallway.py` | T-hallway experiments with the A* path and the hand-built centerline path |
| `challenge_nongaussian_env/` | Zig-zag, spiral, and multimodal corridor paths with heavy-tailed noise |
| `pr2_square_obstacle.json`, `pr2_t_hallway.json` | Test environments built for this project |
| `figures/`, `figuresDemo/` | Output plots and RMSE tables |

## Who built what

The commit history follows the files the two of us traded by email while building the project.

- **William Hasey:** A* path generation and the noisy measurement model, the square obstacle and T-hallway environments, the hand-built T-hallway path, and the demo script that runs all 7 test scenarios.
- **Isaac Heitmann:** the challenging non-Gaussian environments, the EKF and particle filter implementations, and the RMSE evaluation and plotting.
- We wrote the report together.

## Running it

The code depends on course-provided support files that are not in this repository: `pybullet_tools/` (the course's adaptation of Caelan Garrett's [PyBullet Planning](https://pypi.org/project/pybullet-planning/)), the PR2 robot models in `models/`, `utils.py`, and the `pr2doorway.json` and `pr2table.json` environments. With those files in the project folder and `pybullet`, `numpy`, and `matplotlib` installed:

```bash
python demo.py
```
