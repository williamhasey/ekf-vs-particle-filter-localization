#!/usr/bin/env python3
"""
run_filters.py: Main file to demonstrate Kalman Filter and Particle Filter
on robot path planning scenarios.

This script:
1. Generates paths using A* planner from getPath.py
2. Applies Kalman Filter and Particle Filter to noisy measurements
3. Compares filter performance with visualizations and metrics
"""

import sys
import numpy as np
import matplotlib.pyplot as plt
from getPath import plan_with_astar
from filters import run_kalman_filter, run_particle_filter, wrap_angle


def compute_rmse(estimates, ground_truth):
    """
    Compute Root Mean Square Error between estimates and ground truth.
    
    Args:
        estimates: List of estimated poses [(x, y, theta), ...]
        ground_truth: List of true poses [(x, y, theta), ...]
    
    Returns:
        Dictionary with RMSE for x, y, theta, and overall position
    """
    if not estimates or not ground_truth:
        return {'x': float('inf'), 'y': float('inf'), 'theta': float('inf'), 'pos': float('inf')}
    
    # Ensure same length
    n = min(len(estimates), len(ground_truth))
    estimates = estimates[:n]
    ground_truth = ground_truth[:n]
    
    x_errors = [(est[0] - gt[0])**2 for est, gt in zip(estimates, ground_truth)]
    y_errors = [(est[1] - gt[1])**2 for est, gt in zip(estimates, ground_truth)]
    
    # Handle angle wraparound for theta
    theta_errors = []
    for est, gt in zip(estimates, ground_truth):
        diff = wrap_angle(est[2] - gt[2])
        theta_errors.append(diff**2)
    
    # Position error (x, y only)
    pos_errors = [x_err + y_err for x_err, y_err in zip(x_errors, y_errors)]
    
    return {
        'x': np.sqrt(np.mean(x_errors)),
        'y': np.sqrt(np.mean(y_errors)),
        'theta': np.sqrt(np.mean(theta_errors)),
        'pos': np.sqrt(np.mean(pos_errors))
    }


def plot_comparison(true_path, noisy_path, kf_path, pf_path, 
                   title, filename, start_config=None, goal_config=None):
    """
    Plot comparison of true path, noisy measurements, and filter estimates.
    
    Args:
        true_path: List of true poses
        noisy_path: List of noisy measurements
        kf_path: Kalman Filter estimates
        pf_path: Particle Filter estimates
        title: Plot title
        filename: Filename to save plot
        start_config: Starting configuration (x, y, theta)
        goal_config: Goal configuration (x, y, theta)
    """
    plt.figure(figsize=(12, 10))
    
    # Extract x, y coordinates
    true_x = [p[0] for p in true_path]
    true_y = [p[1] for p in true_path]
    noisy_x = [p[0] for p in noisy_path]
    noisy_y = [p[1] for p in noisy_path]
    kf_x = [p[0] for p in kf_path]
    kf_y = [p[1] for p in kf_path]
    pf_x = [p[0] for p in pf_path]
    pf_y = [p[1] for p in pf_path]
    
    # Plot paths
    plt.plot(true_x, true_y, '-', label='True path', linewidth=2.5, 
             color='blue', alpha=0.8)
    plt.plot(noisy_x, noisy_y, 'x', label='Noisy measurements', 
             linewidth=1.5, markersize=4, color='red', alpha=0.5)
    plt.plot(kf_x, kf_y, '--', label='Kalman Filter', linewidth=2, 
             color='green', alpha=0.8)
    plt.plot(pf_x, pf_y, '-.', label='Particle Filter', linewidth=2, 
             color='orange', alpha=0.8)
    
    # Mark start and goal
    if start_config:
        plt.plot(start_config[0], start_config[1], 'go', markersize=14, 
                label='Start', zorder=5, markeredgecolor='darkgreen', markeredgewidth=2)
    
    if goal_config:
        plt.plot(goal_config[0], goal_config[1], 'r*', markersize=18, 
                label='Goal', zorder=5, markeredgecolor='darkred', markeredgewidth=2)
    
    plt.xlabel('x [m]', fontsize=13)
    plt.ylabel('y [m]', fontsize=13)
    plt.title(title, fontsize=15, fontweight='bold')
    plt.axis('equal')
    plt.grid(True, alpha=0.3)
    plt.legend(loc='best', fontsize=11)
    plt.tight_layout()
    plt.savefig(filename, dpi=150)
    print(f"Saved plot to {filename}")
    plt.close()


def plot_error_over_time(true_path, noisy_path, kf_path, pf_path, 
                         title, filename):
    """
    Plot position error over time for noisy measurements and filters.
    
    Args:
        true_path: List of true poses
        noisy_path: List of noisy measurements
        kf_path: Kalman Filter estimates
        pf_path: Particle Filter estimates
        title: Plot title
        filename: Filename to save plot
    """
    n = len(true_path)
    timesteps = range(n)
    
    # Compute position errors at each timestep
    noisy_errors = [np.sqrt((n[0] - t[0])**2 + (n[1] - t[1])**2) 
                   for n, t in zip(noisy_path, true_path)]
    kf_errors = [np.sqrt((k[0] - t[0])**2 + (k[1] - t[1])**2) 
                for k, t in zip(kf_path, true_path)]
    pf_errors = [np.sqrt((p[0] - t[0])**2 + (p[1] - t[1])**2) 
                for p, t in zip(pf_path, true_path)]
    
    plt.figure(figsize=(12, 6))
    plt.plot(timesteps, noisy_errors, 'x-', label='Noisy measurements', 
             linewidth=1.5, markersize=4, color='red', alpha=0.6)
    plt.plot(timesteps, kf_errors, '--', label='Kalman Filter', 
             linewidth=2, color='green', alpha=0.8)
    plt.plot(timesteps, pf_errors, '-.', label='Particle Filter', 
             linewidth=2, color='orange', alpha=0.8)
    
    plt.xlabel('Timestep', fontsize=13)
    plt.ylabel('Position Error [m]', fontsize=13)
    plt.title(title, fontsize=15, fontweight='bold')
    plt.grid(True, alpha=0.3)
    plt.legend(loc='best', fontsize=11)
    plt.tight_layout()
    plt.savefig(filename, dpi=150)
    print(f"Saved error plot to {filename}")
    plt.close()


def run_filter_experiment(env_file, robot_key, goal_config, env_name, 
                          dx=0.1, dy=0.1, dtheta=0.7854, 
                          num_particles=1000, add_theta_noise=True):
    """
    Run complete filter experiment on one environment.
    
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
        heuristic_scale=2.0,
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
    pf_estimates = run_particle_filter(true_path, noisy_path, 
                                      num_particles=num_particles)
    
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
    
    # Compute improvement percentages
    kf_improvement = ((noisy_rmse['pos'] - kf_rmse['pos']) / noisy_rmse['pos']) * 100
    pf_improvement = ((noisy_rmse['pos'] - pf_rmse['pos']) / noisy_rmse['pos']) * 100
    
    print(f"\nImprovement over noisy measurements:")
    print(f"  Kalman Filter:   {kf_improvement:.1f}%")
    print(f"  Particle Filter: {pf_improvement:.1f}%")
    
    # Generate plots
    print("\nGenerating plots...")
    plot_comparison(
        true_path, noisy_path, kf_estimates, pf_estimates,
        f"{env_name} - Filter Comparison",
        f"{env_name}_filter_comparison.png",
        start_config=res['start_config'],
        goal_config=res['goal_config']
    )
    
    plot_error_over_time(
        true_path, noisy_path, kf_estimates, pf_estimates,
        f"{env_name} - Position Error Over Time",
        f"{env_name}_error_over_time.png"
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
    Main function to run filter experiments on all environments.
    """
    print("="*70)
    print("KALMAN FILTER AND PARTICLE FILTER DEMONSTRATION")
    print("="*70)
    print("\nThis script demonstrates state estimation using:")
    print("  1. Kalman Filter (KF)")
    print("  2. Particle Filter (PF)")
    print("\nBoth filters estimate the robot's true position from noisy")
    print("sensor measurements along a planned path.")
    print("="*70)
    
    # Configuration for each environment
    experiments = [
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
            'env_name': 't_hallway',
            'dx': 0.1,
            'dy': 0.1,
            'dtheta': 0.7854,
        },
        {
            'env_file': 'pr2table.json',
            'robot_key': 'pr2',
            'goal_config': (2.0, -1.0, 0.0),  # Closest reachable to (2.5, -1.5)
            'env_name': 'table',
            'dx': 0.1,
            'dy': 0.1,
            'dtheta': 0.7854,
        },
    ]
    
    # Run experiments
    results = {}
    for exp in experiments:
        try:
            result = run_filter_experiment(
                env_file=exp['env_file'],
                robot_key=exp['robot_key'],
                goal_config=exp['goal_config'],
                env_name=exp['env_name'],
                dx=exp['dx'],
                dy=exp['dy'],
                dtheta=exp['dtheta'],
                num_particles=1000,
                add_theta_noise=True
            )
            if result:
                results[exp['env_name']] = result
        except Exception as e:
            print(f"\nERROR in {exp['env_name']}: {e}")
            import traceback
            traceback.print_exc()
    
    # Summary
    print("\n" + "="*70)
    print("SUMMARY OF ALL EXPERIMENTS")
    print("="*70)
    print(f"\n{'Environment':<20} {'KF Pos RMSE':<15} {'PF Pos RMSE':<15} {'KF Impr.':<12} {'PF Impr.':<12}")
    print("-"*70)
    
    for env_name, result in results.items():
        print(f"{env_name:<20} {result['kf_rmse']['pos']:<15.4f} "
              f"{result['pf_rmse']['pos']:<15.4f} "
              f"{result['kf_improvement']:<12.1f}% "
              f"{result['pf_improvement']:<12.1f}%")
    
    print("\n" + "="*70)
    print("All experiments complete!")
    print(f"Generated {len(results) * 2} plots")
    print("="*70)


if __name__ == '__main__':
    main()
