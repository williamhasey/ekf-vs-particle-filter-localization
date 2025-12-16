#!/usr/bin/env python3
"""
demo.py: Comprehensive demonstration of Kalman Filter vs Particle Filter

This script runs all experiments across different environments:
1. A* planned paths (doorway, square obstacle, T-hallway)
2. Manually created T-hallway path
3. Challenging environments (multimodal, nonlinear, non-Gaussian)

Generates filter comparison plots and error over time plots for each scenario.
"""

import sys
import os
import numpy as np
import matplotlib.pyplot as plt
from getPath import plan_with_astar
from filters import run_kalman_filter, run_particle_filter, wrap_angle
from run_filters import compute_rmse, plot_comparison, plot_error_over_time

# Import manual path generators
from t_hallway_run import generate_t_hallway_path, generate_t_hallway_path_noisy
from challenge_nongaussian_env.challenging_environments import (
    generate_symmetric_corridor_path, add_multimodal_noise,
    generate_spiral_path, add_gaussian_noise,
    generate_zigzag_path, add_heavy_tailed_noise
)


def runExperimentOnManualPath(path, noisy_path, env_name, start_config=None, goal_config=None, num_particles=1000):
    """
    Run filter experiment on manually generated path.
    
    Args:
        path: Clean path
        noisy_path: Noisy measurements
        env_name: Name for output files
        start_config: Starting configuration (optional)
        goal_config: Goal configuration (optional)
        num_particles: Number of particles for particle filter
        
    Returns:
        Dictionary with results and metrics
    """
    print(f"\n{'='*70}")
    print(f"Running Filter Experiment: {env_name}")
    print(f"{'='*70}")
    
    print(f"Path has {len(path)} waypoints")
    print(f"Start: ({path[0][0]:.3f}, {path[0][1]:.3f}, {path[0][2]:.3f})")
    print(f"Goal:  ({path[-1][0]:.3f}, {path[-1][1]:.3f}, {path[-1][2]:.3f})")
    
    # Run Kalman Filter
    print("\nRunning Kalman Filter...")
    kf_estimates = run_kalman_filter(path, noisy_path)
    
    # Run Particle Filter
    print(f"Running Particle Filter ({num_particles} particles)...")
    pf_estimates = run_particle_filter(path, noisy_path, num_particles=num_particles)
    
    # Compute RMSE for each method
    print("\n" + "-"*70)
    print("Performance Metrics (RMSE)")
    print("-"*70)
    
    noisy_rmse = compute_rmse(noisy_path, path)
    kf_rmse = compute_rmse(kf_estimates, path)
    pf_rmse = compute_rmse(pf_estimates, path)
    
    print(f"Noisy Measurements:")
    print(f"  Position: {noisy_rmse['pos']:.4f} m")
    print(f"  X:        {noisy_rmse['x']:.4f} m")
    print(f"  Y:        {noisy_rmse['y']:.4f} m")
    print(f"  Theta:    {noisy_rmse['theta']:.4f} rad")
    
    print(f"\nKalman Filter:")
    print(f"  Position: {kf_rmse['pos']:.4f} m")
    print(f"  X:        {kf_rmse['x']:.4f} m")
    print(f"  Y:        {kf_rmse['y']:.4f} m")
    print(f"  Theta:    {kf_rmse['theta']:.4f} rad")
    
    print(f"\nParticle Filter:")
    print(f"  Position: {pf_rmse['pos']:.4f} m")
    print(f"  X:        {pf_rmse['x']:.4f} m")
    print(f"  Y:        {pf_rmse['y']:.4f} m")
    print(f"  Theta:    {pf_rmse['theta']:.4f} rad")
    
    # Compute improvement percentages
    kf_improvement = ((noisy_rmse['pos'] - kf_rmse['pos']) / noisy_rmse['pos']) * 100
    pf_improvement = ((noisy_rmse['pos'] - pf_rmse['pos']) / noisy_rmse['pos']) * 100
    
    print(f"\nImprovement over noisy measurements:")
    print(f"  Kalman Filter:   {kf_improvement:.1f}%")
    print(f"  Particle Filter: {pf_improvement:.1f}%")
    
    # Generate plots
    print("\nGenerating plots...")
    
    # Create figures directory if it doesn't exist
    os.makedirs('figuresDemo', exist_ok=True)
    
    plot_comparison(
        path, noisy_path, kf_estimates, pf_estimates,
        f"{env_name} - Filter Comparison",
        f"figuresDemo/{env_name}_filter_comparison.png",
        start_config=start_config,
        goal_config=goal_config
    )
    
    plot_error_over_time(
        path, noisy_path, kf_estimates, pf_estimates,
        f"{env_name} - Position Error Over Time",
        f"figuresDemo/{env_name}_error_over_time.png"
    )
    
    return {
        'true_path': path,
        'noisy_path': noisy_path,
        'kf_estimates': kf_estimates,
        'pf_estimates': pf_estimates,
        'noisy_rmse': noisy_rmse,
        'kf_rmse': kf_rmse,
        'pf_rmse': pf_rmse,
        'kf_improvement': kf_improvement,
        'pf_improvement': pf_improvement
    }


def runExperimentOnAstarPath(env_file, robot_key, goal_config, env_name, 
                               dx=0.1, dy=0.1, dtheta=0.7854, 
                               num_particles=1000, add_theta_noise=True):
    """
    Run complete filter experiment on A* planned path.
    
    Args:
        env_file: Environment JSON file
        robot_key: Robot key in environment
        goal_config: Goal configuration (x, y, theta)
        env_name: Name for output files
        dx, dy, dtheta: Discretization parameters
        num_particles: Number of particles for particle filter
        add_theta_noise: Whether to add noise to theta measurements
    
    Returns:
        Dictionary with results and metrics
    """
    print(f"\n{'='*70}")
    print(f"Running Filter Experiment: {env_name}")
    print(f"{'='*70}")
    
    # Run A* planner to get path and noisy measurements
    print("Running A* planner...")
    res = plan_with_astar(
        env_file=env_file,
        robot_key=robot_key,
        goal_config=goal_config,
        dx=dx,
        dy=dy,
        dtheta=dtheta,
        variant='8',
        max_iter=100000,
        heuristic_scale=1.0,
        goal_tolerance=0.5,
        use_gui=False,
        add_theta_noise=add_theta_noise,
        rng_seed=42  # For reproducibility
    )
    
    true_path = res['path']
    noisy_path = res['noisy_path']
    
    if not true_path:
        print("ERROR: No path found by planner!")
        return None
    
    print(f"Path found with {len(true_path)} waypoints")
    print(f"Start: ({true_path[0][0]:.3f}, {true_path[0][1]:.3f}, {true_path[0][2]:.3f})")
    print(f"Goal:  ({true_path[-1][0]:.3f}, {true_path[-1][1]:.3f}, {true_path[-1][2]:.3f})")
    
    # Run Kalman Filter
    print("\nRunning Kalman Filter...")
    kf_estimates = run_kalman_filter(true_path, noisy_path)
    
    # Run Particle Filter
    print(f"Running Particle Filter ({num_particles} particles)...")
    pf_estimates = run_particle_filter(true_path, noisy_path, num_particles=num_particles)
    
    # Compute RMSE for each method
    print("\n" + "-"*70)
    print("Performance Metrics (RMSE)")
    print("-"*70)
    
    noisy_rmse = compute_rmse(noisy_path, true_path)
    kf_rmse = compute_rmse(kf_estimates, true_path)
    pf_rmse = compute_rmse(pf_estimates, true_path)
    
    print(f"Noisy Measurements:")
    print(f"  Position: {noisy_rmse['pos']:.4f} m")
    print(f"  X:        {noisy_rmse['x']:.4f} m")
    print(f"  Y:        {noisy_rmse['y']:.4f} m")
    print(f"  Theta:    {noisy_rmse['theta']:.4f} rad")
    
    print(f"\nKalman Filter:")
    print(f"  Position: {kf_rmse['pos']:.4f} m")
    print(f"  X:        {kf_rmse['x']:.4f} m")
    print(f"  Y:        {kf_rmse['y']:.4f} m")
    print(f"  Theta:    {kf_rmse['theta']:.4f} rad")
    
    print(f"\nParticle Filter:")
    print(f"  Position: {pf_rmse['pos']:.4f} m")
    print(f"  X:        {pf_rmse['x']:.4f} m")
    print(f"  Y:        {pf_rmse['y']:.4f} m")
    print(f"  Theta:    {pf_rmse['theta']:.4f} rad")
    
    #compute improvement percentages
    kf_improvement = ((noisy_rmse['pos'] - kf_rmse['pos']) / noisy_rmse['pos']) * 100
    pf_improvement = ((noisy_rmse['pos'] - pf_rmse['pos']) / noisy_rmse['pos']) * 100
    
    print(f"\nImprovement over noisy measurements:")
    print(f"  Kalman Filter:   {kf_improvement:.1f}%")
    print(f"  Particle Filter: {pf_improvement:.1f}%")
    
    #plots
    print("\nGenerating plots...")
    
    #create figures directory if it doesn't exist
    os.makedirs('figuresDemo', exist_ok=True)
    
    plot_comparison(
        true_path, noisy_path, kf_estimates, pf_estimates,
        f"{env_name} - Filter Comparison",
        f"figuresDemo/{env_name}_filter_comparison.png",
        start_config=res['start_config'],
        goal_config=res['goal_config']
    )
    
    plot_error_over_time(
        true_path, noisy_path, kf_estimates, pf_estimates,
        f"{env_name} - Position Error Over Time",
        f"figuresDemo/{env_name}_error_over_time.png"
    )
    
    return {
        'true_path': true_path,
        'noisy_path': noisy_path,
        'kf_estimates': kf_estimates,
        'pf_estimates': pf_estimates,
        'noisy_rmse': noisy_rmse,
        'kf_rmse': kf_rmse,
        'pf_rmse': pf_rmse,
        'kf_improvement': kf_improvement,
        'pf_improvement': pf_improvement
    }


def main():
    """
    runs a demo script to satisfy the project requirements
    """

    print("="*70)
    print("COMPREHENSIVE KALMAN FILTER AND PARTICLE FILTER DEMONSTRATION")
    print("="*70)
    print("\nThis script demonstrates state estimation using:")
    print("  1. Kalman Filter (KF)")
    print("  2. Particle Filter (PF)")
    print("\nRunning experiments on:")
    print("  - A* planned paths in 3 different environments (doorway, square_obstacle, t_hallway_astar)")
    print("  - Manually created T-hallway path")
    print("  - Challenging environments (3 environments)")
    print("\n⏱️  Expected runtime: 30-60 seconds")
    print("\n This script does not require any packages other than the ones assumed to be had according to the project specs")
    print("="*70)
    results = {}
    



    # ========================================================================
    # PART 1: A* PLANNED PATHS
    # ========================================================================



    print("\n" + "="*70)
    print("PART 1: A* PLANNED PATHS")
    print("="*70)
    
    astar_experiments = [
        {
            'env_file': 'pr2doorway.json',
            'robot_key': 'pr2',
            'goal_config': (2.6, -1.3, -1.5708),
            'env_name': 'doorway',
            'dx': 0.1,
            'dy': 0.1,
            'dtheta': 0.7854,
        },
        {
            'env_file': 'pr2_square_obstacle.json',
            'robot_key': 'pr2',
            'goal_config': (1.3, 1.3, 0.0),
            'env_name': 'square_obstacle',
            'dx': 0.1,
            'dy': 0.1,
            'dtheta': 0.7854,
        },
        {
            'env_file': 'pr2_t_hallway.json',
            'robot_key': 'pr2',
            'goal_config': (-3.0, 2.0, 0.0),
            'env_name': 't_hallway_astar',
            'dx': 0.1,
            'dy': 0.1,
            'dtheta': 0.7854,
        },
    ]
    for experiment in astar_experiments:
        try:
            result = runExperimentOnAstarPath(
                env_file=experiment['env_file'],
                robot_key=experiment['robot_key'],
                goal_config=experiment['goal_config'],
                env_name=experiment['env_name'],
                dx=experiment['dx'],
                dy=experiment['dy'],
                dtheta=experiment['dtheta'],
                num_particles=1000,
                add_theta_noise=True
            )
            if result:
                results[experiment['env_name']] = result
        except Exception as e:
            print(f"\nERROR in {experiment['env_name']}: {e}")
            import traceback
            traceback.print_exc()
    
    # ========================================================================
    # PART 2: MANUALLY CREATED T-HALLWAY PATH
    # ========================================================================




    print("\n" + "="*70)
    print("PART 2: MANUALLY CREATED T-HALLWAY PATH")
    print("="*70)
    
    try:
        start = (0.0, -5.0, 0.0)
        intermediate = (0.0, 2.0, 0.0)
        goal = (-3.5, 2.0, 0.0)
        
        t_path = generate_t_hallway_path(start, intermediate, goal, step_size=0.1)
        t_noisyPath = generate_t_hallway_path_noisy(t_path, rng=np.random.default_rng(42))
        
        result = runExperimentOnManualPath(
            t_path, t_noisyPath, 't_hallway_manual',
            start_config=start, goal_config=goal,
            num_particles=1000
        )
        if result:
            results['t_hallway_manual'] = result
    except Exception as e:
        print(f"\nERROR in t_hallway_manual: {e}")
        import traceback
        traceback.print_exc()
    
    # ========================================================================
    # PART 3: CHALLENGING ENVIRONMENTS
    # ========================================================================
    print("\n" + "="*70)
    print("PART 3: CHALLENGING ENVIRONMENTS")
    print("="*70)
    
    rng = np.random.default_rng(42)
    
    #example 1: multimodal
    try:
        print("\n--- Scenario 1: Multimodal Uncertainty (Symmetric Corridor) ---")
        corridor_path = generate_symmetric_corridor_path(step_size=0.1)
        corridor_noisy = add_multimodal_noise(corridor_path, pos_std=0.15, yaw_std=0.15, rng=rng)
        
        result = runExperimentOnManualPath(
            corridor_path, corridor_noisy, 'multimodal_corridor',
            start_config=corridor_path[0], goal_config=corridor_path[-1],
            num_particles=2000  #more particles for multimodal
        )
        if result:
            results['multimodal_corridor'] = result
    except Exception as e:
        print(f"\nERROR in multimodal_corridor: {e}")
        import traceback
        traceback.print_exc()
    
    #example 2: highly nonlinear dynamics
    try:
        print("\n--- Scenario 2: Highly Nonlinear Dynamics (Spiral) ---")
        spiral_path = generate_spiral_path(step_size=0.1, num_turns=2)
        spiral_noisy = add_gaussian_noise(spiral_path, pos_std=0.12, yaw_std=0.12, rng=rng)
        
        result = runExperimentOnManualPath(
            spiral_path, spiral_noisy, 'nonlinear_spiral',
            start_config=spiral_path[0], goal_config=spiral_path[-1],
            num_particles=1500
        )
        if result:
            results['nonlinear_spiral'] = result
    except Exception as e:
        print(f"\nERROR in nonlinear_spiral: {e}")
        import traceback
        traceback.print_exc()
    
    #example 3: non-gaussian noise
    try:
        print("\n--- Scenario 3: Non-Gaussian Noise (Zigzag with outliers) ---")
        zigzag_path = generate_zigzag_path(step_size=0.1, num_segments=6)
        zigzag_noisy = add_heavy_tailed_noise(zigzag_path, pos_std=0.12, yaw_std=0.12, 
                                               outlier_prob=0.25, rng=rng)
        
        result = runExperimentOnManualPath(
            zigzag_path, zigzag_noisy, 'nongaussian_zigzag',
            start_config=zigzag_path[0], goal_config=zigzag_path[-1],
            num_particles=1500
        )
        if result:
            results['nongaussian_zigzag'] = result
    except Exception as e:
        print(f"\nERROR in nongaussian_zigzag: {e}")
        import traceback
        traceback.print_exc()
    
    # ========================================================================
    # SUMMARY
    # ========================================================================


    
    print("\n" + "="*70)
    print("SUMMARY OF ALL EXPERIMENTS")
    print("="*70)
    print(f"\n{'Environment':<25} {'KF Pos RMSE':<15} {'PF Pos RMSE':<15} {'KF Impr.':<12} {'PF Impr.':<12}")
    print("-"*80)
    
    for env_name, result in results.items():
        print(f"{env_name:<25} {result['kf_rmse']['pos']:<15.4f} "
              f"{result['pf_rmse']['pos']:<15.4f} "
              f"{result['kf_improvement']:<12.1f}% "
              f"{result['pf_improvement']:<12.1f}%")
    
    #save data
    print("\nSaving summary to figuresDemo/rmse_summary.csv...")
    os.makedirs('figuresDemo', exist_ok=True)
    with open('figuresDemo/rmse_summary.csv', 'w') as f:
        f.write("Environment,Noisy_Pos_RMSE,KF_Pos_RMSE,PF_Pos_RMSE,KF_Improvement_%,PF_Improvement_%\n")
        for env_name, result in results.items():
            f.write(f"{env_name},{result['noisy_rmse']['pos']:.4f},"
                   f"{result['kf_rmse']['pos']:.4f},{result['pf_rmse']['pos']:.4f},"
                   f"{result['kf_improvement']:.2f},{result['pf_improvement']:.2f}\n")
    
    print("\n" + "="*70)
    print("ALL EXPERIMENTS COMPLETE!")
    print(f"Generated {len(results) * 2} plots in figuresDemo/ directory")
    print("Summary saved to figuresDemo/rmse_summary.csv")
    print("="*70)


if __name__ == '__main__':
    main()
