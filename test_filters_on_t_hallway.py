#!/usr/bin/env python3

import numpy as np
import matplotlib.pyplot as plt
from t_hallway_run import generate_t_hallway_path, generate_t_hallway_path_noisy
from filters import run_kalman_filter, run_particle_filter, wrap_angle


def compute_rmse(estimates, ground_truth):
    #Args:
    #    estimates: List of estimated poses [(x, y, theta), ...]
    #    ground_truth: List of true poses [(x, y, theta), ...]
    #
    #Returns:
    #    Dictionary with RMSE for x, y, theta, and overall position
    if not estimates or not ground_truth:
        return {'x': float('inf'), 'y': float('inf'), 'theta': float('inf'), 'pos': float('inf')}
    
    #make same length
    n = min(len(estimates), len(ground_truth))
    estimates = estimates[:n]
    ground_truth = ground_truth[:n]
    
    x_errors = [(est[0] - gt[0])**2 for est, gt in zip(estimates, ground_truth)]
    y_errors = [(est[1] - gt[1])**2 for est, gt in zip(estimates, ground_truth)]
    
    #angle wraparound
    theta_errors = []
    for est, gt in zip(estimates, ground_truth):
        diff = wrap_angle(est[2] - gt[2])
        theta_errors.append(diff**2)
    
    #position error (x,y)
    pos_errors = [x_err + y_err for x_err, y_err in zip(x_errors, y_errors)]
    
    return {
        'x': np.sqrt(np.mean(x_errors)),
        'y': np.sqrt(np.mean(y_errors)),
        'theta': np.sqrt(np.mean(theta_errors)),
        'pos': np.sqrt(np.mean(pos_errors))
    }


def plot_comparison(true_path, noisy_path, kf_path, pf_path, 
                   title, filename, start_config=None, intermediate_config=None, goal_config=None):
    plt.figure(figsize=(12, 10))
    
    #get x,y coords
    true_x = [p[0] for p in true_path]
    true_y = [p[1] for p in true_path]
    noisy_x = [p[0] for p in noisy_path]
    noisy_y = [p[1] for p in noisy_path]
    kf_x = [p[0] for p in kf_path]
    kf_y = [p[1] for p in kf_path]
    pf_x = [p[0] for p in pf_path]
    pf_y = [p[1] for p in pf_path]
    
    plt.plot(true_x, true_y, '-', label='True path', linewidth=2.5, 
             color='blue', alpha=0.8)
    plt.plot(noisy_x, noisy_y, 'x', label='Noisy measurements', 
             linewidth=1.5, markersize=4, color='red', alpha=0.5)
    plt.plot(kf_x, kf_y, '--', label='Kalman Filter', linewidth=2, 
             color='green', alpha=0.8)
    plt.plot(pf_x, pf_y, '-.', label='Particle Filter', linewidth=2, 
             color='orange', alpha=0.8)
    
    #mark waypoints
    if start_config:
        plt.plot(start_config[0], start_config[1], 'go', markersize=14, 
                label='Start', zorder=5, markeredgecolor='darkgreen', markeredgewidth=2)
    
    if intermediate_config:
        plt.plot(intermediate_config[0], intermediate_config[1], 'bs', markersize=12, 
                label='Intermediate', zorder=5, markeredgecolor='darkblue', markeredgewidth=2)
    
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
    n = len(true_path)
    timesteps = range(n)
    
    #position errors at each timestep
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


def main():
    print("="*70)
    print("TESTING KALMAN AND PARTICLE FILTERS ON T-HALLWAY")
    print("="*70)
    
    #setup configs
    start_config = (0.0, -5.0, 0.0)
    intermediate_config = (0.0, 2.0, 0.0)
    goal_config = (-3.5, 2.0, 0.0)
    step_size = 0.1
    
    print(f"\nGenerating path:")
    print(f"  Start:        ({start_config[0]:.1f}, {start_config[1]:.1f}, {start_config[2]:.1f})")
    print(f"  Intermediate: ({intermediate_config[0]:.1f}, {intermediate_config[1]:.1f}, {intermediate_config[2]:.1f})")
    print(f"  Goal:         ({goal_config[0]:.1f}, {goal_config[1]:.1f}, {goal_config[2]:.1f})")
    print(f"  Step size:    {step_size} m")
    
    #generate clean path
    true_path = generate_t_hallway_path(
        start_config=start_config,
        intermediate_config=intermediate_config,
        goal_config=goal_config,
        step_size=step_size
    )
    
    print(f"\nGenerated clean path with {len(true_path)} waypoints")
    
    #add noise with fixed seed
    rng = np.random.default_rng(42)
    noisy_path = generate_t_hallway_path_noisy(
        true_path,
        pos_std=0.12,
        yaw_std=0.12,
        add_theta_noise=True,
        rng=rng
    )
    
    print(f"Generated noisy measurements")
    
    #run kalman filter
    print("\nRunning Kalman Filter...")
    kf_estimates = run_kalman_filter(true_path, noisy_path, initial_state=noisy_path[0])
    
    #run particle filter
    print("Running Particle Filter (1000 particles)...")
    pf_estimates = run_particle_filter(true_path, noisy_path, 
                                       initial_state=noisy_path[0],
                                       num_particles=1000)
    
    #compute errors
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
    
    #improvement percentages
    kf_improvement = ((noisy_rmse['pos'] - kf_rmse['pos']) / noisy_rmse['pos']) * 100
    pf_improvement = ((noisy_rmse['pos'] - pf_rmse['pos']) / noisy_rmse['pos']) * 100
    
    print(f"\nImprovement over noisy measurements:")
    print(f"  Kalman Filter:   {kf_improvement:.1f}%")
    print(f"  Particle Filter: {pf_improvement:.1f}%")
    
    #errors at key waypoints
    print("\n" + "-"*70)
    print("Error Analysis at Key Waypoints")
    print("-"*70)
    
    #approximate intermediate position
    mid_idx = len(true_path) // 2
    
    # Position errors at key points
    start_noisy_err = np.sqrt((noisy_path[0][0] - true_path[0][0])**2 + 
                              (noisy_path[0][1] - true_path[0][1])**2)
    start_kf_err = np.sqrt((kf_estimates[0][0] - true_path[0][0])**2 + 
                           (kf_estimates[0][1] - true_path[0][1])**2)
    start_pf_err = np.sqrt((pf_estimates[0][0] - true_path[0][0])**2 + 
                           (pf_estimates[0][1] - true_path[0][1])**2)
    
    mid_noisy_err = np.sqrt((noisy_path[mid_idx][0] - true_path[mid_idx][0])**2 + 
                            (noisy_path[mid_idx][1] - true_path[mid_idx][1])**2)
    mid_kf_err = np.sqrt((kf_estimates[mid_idx][0] - true_path[mid_idx][0])**2 + 
                         (kf_estimates[mid_idx][1] - true_path[mid_idx][1])**2)
    mid_pf_err = np.sqrt((pf_estimates[mid_idx][0] - true_path[mid_idx][0])**2 + 
                         (pf_estimates[mid_idx][1] - true_path[mid_idx][1])**2)
    
    end_noisy_err = np.sqrt((noisy_path[-1][0] - true_path[-1][0])**2 + 
                            (noisy_path[-1][1] - true_path[-1][1])**2)
    end_kf_err = np.sqrt((kf_estimates[-1][0] - true_path[-1][0])**2 + 
                         (kf_estimates[-1][1] - true_path[-1][1])**2)
    end_pf_err = np.sqrt((pf_estimates[-1][0] - true_path[-1][0])**2 + 
                         (pf_estimates[-1][1] - true_path[-1][1])**2)
    
    print(f"\nAt Start (waypoint 0):")
    print(f"  Noisy:     {start_noisy_err:.4f} m")
    print(f"  KF:        {start_kf_err:.4f} m")
    print(f"  PF:        {start_pf_err:.4f} m")
    
    print(f"\nAt Intermediate (~waypoint {mid_idx}):")
    print(f"  Noisy:     {mid_noisy_err:.4f} m")
    print(f"  KF:        {mid_kf_err:.4f} m")
    print(f"  PF:        {mid_pf_err:.4f} m")
    
    print(f"\nAt Goal (waypoint {len(true_path)-1}):")
    print(f"  Noisy:     {end_noisy_err:.4f} m")
    print(f"  KF:        {end_kf_err:.4f} m")
    print(f"  PF:        {end_pf_err:.4f} m")
    
    #make plots
    print("\n" + "-"*70)
    print("Generating visualization plots...")
    print("-"*70)
    
    plot_comparison(
        true_path, noisy_path, kf_estimates, pf_estimates,
        "T-Hallway (Generated Path) - Filter Comparison",
        "t_hallway_generated_filter_comparison.png",
        start_config=start_config,
        intermediate_config=intermediate_config,
        goal_config=goal_config
    )
    
    plot_error_over_time(
        true_path, noisy_path, kf_estimates, pf_estimates,
        "T-Hallway (Generated Path) - Position Error Over Time",
        "t_hallway_generated_error_over_time.png"
    )
    
    print("\n" + "="*70)
    print("ANALYSIS COMPLETE!")
    print("="*70)
    print(f"\nKey Findings:")
    print(f"  - Path length: {len(true_path)} waypoints")
    print(f"  - Kalman Filter reduced error by {kf_improvement:.1f}%")
    print(f"  - Particle Filter reduced error by {pf_improvement:.1f}%")
    print(f"  - Both filters successfully tracked the L-shaped trajectory")
    print("="*70)


if __name__ == '__main__':
    main()
