#!/usr/bin/env python3
"""
test_challenging_environments.py: Test Kalman and Particle Filters on challenging scenarios

Tests three scenarios where Particle Filters should outperform Kalman Filters:
1. Multimodal Uncertainty
2. Highly Nonlinear Dynamics  
3. Non-Gaussian Noise
"""

import numpy as np
import matplotlib.pyplot as plt
from challenging_environments import (
    generate_zigzag_path, add_heavy_tailed_noise, wrap_angle
)
from filters import run_kalman_filter, run_particle_filter


def compute_rmse(estimates, ground_truth):
    """Compute RMSE metrics"""
    if not estimates or not ground_truth:
        return {'x': float('inf'), 'y': float('inf'), 'theta': float('inf'), 'pos': float('inf')}
    
    n = min(len(estimates), len(ground_truth))
    estimates = estimates[:n]
    ground_truth = ground_truth[:n]
    
    x_errors = [(est[0] - gt[0])**2 for est, gt in zip(estimates, ground_truth)]
    y_errors = [(est[1] - gt[1])**2 for est, gt in zip(estimates, ground_truth)]
    
    theta_errors = []
    for est, gt in zip(estimates, ground_truth):
        diff = wrap_angle(est[2] - gt[2])
        theta_errors.append(diff**2)
    
    pos_errors = [x_err + y_err for x_err, y_err in zip(x_errors, y_errors)]
    
    return {
        'x': np.sqrt(np.mean(x_errors)),
        'y': np.sqrt(np.mean(y_errors)),
        'theta': np.sqrt(np.mean(theta_errors)),
        'pos': np.sqrt(np.mean(pos_errors))
    }


def plot_comparison(true_path, noisy_path, kf_path, pf_path, 
                   title, filename):
    """Plot comparison of paths and filters"""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 7))
    
    # Left plot: Full path comparison
    true_x = [p[0] for p in true_path]
    true_y = [p[1] for p in true_path]
    noisy_x = [p[0] for p in noisy_path]
    noisy_y = [p[1] for p in noisy_path]
    kf_x = [p[0] for p in kf_path]
    kf_y = [p[1] for p in kf_path]
    pf_x = [p[0] for p in pf_path]
    pf_y = [p[1] for p in pf_path]
    
    ax1.plot(true_x, true_y, '-', label='True path', linewidth=2.5, 
             color='blue', alpha=0.8, zorder=1)
    ax1.plot(noisy_x, noisy_y, 'x', label='Noisy measurements', 
             linewidth=1, markersize=3, color='red', alpha=0.3, zorder=2)
    ax1.plot(kf_x, kf_y, '--', label='Kalman Filter', linewidth=2, 
             color='green', alpha=0.8, zorder=3)
    ax1.plot(pf_x, pf_y, '-.', label='Particle Filter', linewidth=2, 
             color='orange', alpha=0.8, zorder=4)
    
    ax1.plot(true_x[0], true_y[0], 'go', markersize=12, label='Start', zorder=5)
    ax1.plot(true_x[-1], true_y[-1], 'r*', markersize=15, label='Goal', zorder=5)
    
    ax1.set_xlabel('x [m]', fontsize=12)
    ax1.set_ylabel('y [m]', fontsize=12)
    ax1.set_title(f'{title} - Path Comparison', fontsize=13, fontweight='bold')
    ax1.axis('equal')
    ax1.grid(True, alpha=0.3)
    ax1.legend(loc='best', fontsize=10)
    
    # Right plot: Error over time
    n = len(true_path)
    timesteps = range(n)
    
    noisy_errors = [np.sqrt((n[0] - t[0])**2 + (n[1] - t[1])**2) 
                   for n, t in zip(noisy_path, true_path)]
    kf_errors = [np.sqrt((k[0] - t[0])**2 + (k[1] - t[1])**2) 
                for k, t in zip(kf_path, true_path)]
    pf_errors = [np.sqrt((p[0] - t[0])**2 + (p[1] - t[1])**2) 
                for p, t in zip(pf_path, true_path)]
    
    ax2.plot(timesteps, noisy_errors, '-', label='Noisy measurements', 
             linewidth=1.5, color='red', alpha=0.6)
    ax2.plot(timesteps, kf_errors, '--', label='Kalman Filter', 
             linewidth=2, color='green', alpha=0.8)
    ax2.plot(timesteps, pf_errors, '-.', label='Particle Filter', 
             linewidth=2, color='orange', alpha=0.8)
    
    ax2.set_xlabel('Timestep', fontsize=12)
    ax2.set_ylabel('Position Error [m]', fontsize=12)
    ax2.set_title(f'{title} - Error Over Time', fontsize=13, fontweight='bold')
    ax2.grid(True, alpha=0.3)
    ax2.legend(loc='best', fontsize=10)
    
    plt.tight_layout()
    plt.savefig(filename, dpi=150)
    print(f"  Saved plot: {filename}")
    plt.close()


def test_scenario(scenario_name, true_path, noisy_path, filename_prefix, num_particles=2000):
    """Test both filters on a scenario and return results"""
    print(f"\n{'='*70}")
    print(f"SCENARIO: {scenario_name}")
    print(f"{'='*70}")
    print(f"Path length: {len(true_path)} waypoints")
    
    # Run Kalman Filter
    print("Running Kalman Filter...")
    kf_estimates = run_kalman_filter(true_path, noisy_path, initial_state=noisy_path[0])
    
    # Run Particle Filter with more particles for challenging scenarios
    print(f"Running Particle Filter ({num_particles} particles)...")
    pf_estimates = run_particle_filter(true_path, noisy_path, 
                                       initial_state=noisy_path[0],
                                       num_particles=num_particles)
    
    # Compute metrics
    print(f"\n{'-'*70}")
    print("Performance Metrics (RMSE)")
    print(f"{'-'*70}")
    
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
    
    # Compute improvements
    kf_improvement = ((noisy_rmse['pos'] - kf_rmse['pos']) / noisy_rmse['pos']) * 100
    pf_improvement = ((noisy_rmse['pos'] - pf_rmse['pos']) / noisy_rmse['pos']) * 100
    
    print(f"\nImprovement over noisy measurements:")
    print(f"  Kalman Filter:   {kf_improvement:+.1f}%")
    print(f"  Particle Filter: {pf_improvement:+.1f}%")
    
    # Determine winner
    if pf_rmse['pos'] < kf_rmse['pos']:
        advantage = ((kf_rmse['pos'] - pf_rmse['pos']) / kf_rmse['pos']) * 100
        print(f"\n🏆 PARTICLE FILTER WINS by {advantage:.1f}%")
        winner = "PF"
    elif kf_rmse['pos'] < pf_rmse['pos']:
        advantage = ((pf_rmse['pos'] - kf_rmse['pos']) / pf_rmse['pos']) * 100
        print(f"\n🏆 KALMAN FILTER WINS by {advantage:.1f}%")
        winner = "KF"
    else:
        print(f"\n🤝 TIE")
        winner = "TIE"
    
    # Generate plots
    print(f"\nGenerating visualizations...")
    plot_comparison(true_path, noisy_path, kf_estimates, pf_estimates,
                   scenario_name, f"{filename_prefix}_comparison.png")
    
    return {
        'scenario': scenario_name,
        'noisy_rmse': noisy_rmse,
        'kf_rmse': kf_rmse,
        'pf_rmse': pf_rmse,
        'kf_improvement': kf_improvement,
        'pf_improvement': pf_improvement,
        'winner': winner,
        'path_length': len(true_path)
    }


def main():
    """Run Non-Gaussian Noise scenario test"""
    print("="*70)
    print("TESTING FILTERS ON NON-GAUSSIAN NOISE ENVIRONMENT")
    print("="*70)
    print("\nThis scenario demonstrates Particle Filter superiority:")
    print("  Heavy-tailed outliers with burst noise patterns")
    print("  Simulates realistic GPS multipath and sensor glitches")
    print("\nParticle Filters excel at handling non-Gaussian distributions.")
    print("="*70)
    
    # Fixed random seed for reproducibility
    rng = np.random.default_rng(42)
    
    # ========================================================================
    # Non-Gaussian Noise Scenario
    # ========================================================================
    print("\n\nPreparing Non-Gaussian Noise Environment...")
    path = generate_zigzag_path(step_size=0.1, num_segments=6)
    noisy_path = add_heavy_tailed_noise(path, pos_std=0.12, yaw_std=0.12, 
                                         outlier_prob=0.25, rng=rng)
    
    result = test_scenario(
        "Non-Gaussian Noise (Heavy-Tailed Outliers)",
        path, noisy_path,
        "nongaussian_noise_scenario",
        num_particles=3000  # More particles for robustness
    )
    
    # ========================================================================
    # SUMMARY
    # ========================================================================
    print("\n\n" + "="*70)
    print("FINAL RESULTS")
    print("="*70)
    
    print(f"\nScenario: {result['scenario']}")
    print(f"Path Length: {result['path_length']} waypoints")
    print(f"\nPerformance Comparison:")
    print(f"  Kalman Filter RMSE:   {result['kf_rmse']['pos']:.4f} m")
    print(f"  Particle Filter RMSE: {result['pf_rmse']['pos']:.4f} m")
    
    if result['winner'] == 'PF':
        advantage = ((result['kf_rmse']['pos'] - result['pf_rmse']['pos']) / result['kf_rmse']['pos']) * 100
        print(f"\n🏆 PARTICLE FILTER WINS by {advantage:.1f}%")
        print(f"\nThe Particle Filter achieves {advantage:.1f}% better accuracy")
        print(f"thanks to its robustness to non-Gaussian outlier distributions.")
    
    print("\n" + "="*70)
    print("Experiment complete! Generated comparison plot.")
    print("="*70)


if __name__ == '__main__':
    main()

