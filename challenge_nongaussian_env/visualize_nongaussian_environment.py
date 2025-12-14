"""
Visualization script for the Non-Gaussian Noise environment.
Shows the zigzag path, outlier locations, and noise characteristics.
"""
import numpy as np
import matplotlib.pyplot as plt
from challenging_environments import generate_zigzag_path, add_heavy_tailed_noise, wrap_angle

def visualize_nongaussian_environment():
    """Create comprehensive visualization of the Non-Gaussian environment."""
    
    # Generate the zigzag path
    true_path = np.array(generate_zigzag_path())
    
    # Generate noisy measurements
    dt = 0.1
    process_noise = 0.01
    measurement_noise = 0.12
    
    noisy_measurements = np.array(add_heavy_tailed_noise(
        true_path.tolist(), pos_std=measurement_noise, yaw_std=measurement_noise, outlier_prob=0.25
    ))
    
    # Create figure with multiple subplots
    fig = plt.figure(figsize=(16, 10))
    
    # 1. Main path visualization with outliers highlighted
    ax1 = plt.subplot(2, 3, 1)
    
    # Plot true path
    ax1.plot(true_path[:, 0], true_path[:, 1], 'g-', linewidth=2, label='True Path', alpha=0.7)
    
    # Identify outliers (measurements far from true positions)
    errors = np.linalg.norm(noisy_measurements[:, :2] - true_path[:, :2], axis=1)
    outlier_threshold = 0.5  # meters
    outlier_indices = errors > outlier_threshold
    normal_indices = ~outlier_indices
    
    # Plot normal measurements and outliers separately
    ax1.scatter(noisy_measurements[normal_indices, 0], noisy_measurements[normal_indices, 1], 
               c='blue', s=20, alpha=0.5, label='Normal Measurements')
    ax1.scatter(noisy_measurements[outlier_indices, 0], noisy_measurements[outlier_indices, 1], 
               c='red', s=50, alpha=0.7, marker='x', label='Outlier Measurements', linewidths=2)
    
    ax1.set_xlabel('X Position (m)', fontsize=11)
    ax1.set_ylabel('Y Position (m)', fontsize=11)
    ax1.set_title('Non-Gaussian Environment: Zigzag Path with Outliers', fontsize=12, fontweight='bold')
    ax1.legend(fontsize=9)
    ax1.grid(True, alpha=0.3)
    ax1.axis('equal')
    
    # 2. Position error over time
    ax2 = plt.subplot(2, 3, 2)
    time_steps = np.arange(len(errors)) * dt
    ax2.plot(time_steps, errors, 'b-', linewidth=1, alpha=0.7)
    ax2.axhline(y=outlier_threshold, color='r', linestyle='--', label='Outlier Threshold')
    ax2.fill_between(time_steps, 0, errors, where=outlier_indices, alpha=0.3, color='red', label='Outlier Regions')
    ax2.set_xlabel('Time (s)', fontsize=11)
    ax2.set_ylabel('Position Error (m)', fontsize=11)
    ax2.set_title('Measurement Error Over Time', fontsize=12, fontweight='bold')
    ax2.legend(fontsize=9)
    ax2.grid(True, alpha=0.3)
    
    # 3. Error distribution histogram
    ax3 = plt.subplot(2, 3, 3)
    
    # Plot histogram of X errors
    x_errors = noisy_measurements[:, 0] - true_path[:, 0]
    y_errors = noisy_measurements[:, 1] - true_path[:, 1]
    
    ax3.hist(x_errors, bins=50, alpha=0.5, label='X Error', color='blue', density=True)
    ax3.hist(y_errors, bins=50, alpha=0.5, label='Y Error', color='green', density=True)
    
    # Overlay Gaussian distribution for comparison
    x_range = np.linspace(-2, 2, 200)
    gaussian = (1 / (measurement_noise * np.sqrt(2 * np.pi))) * np.exp(-0.5 * (x_range / measurement_noise)**2)
    ax3.plot(x_range, gaussian, 'r--', linewidth=2, label='Gaussian (σ=0.12)', alpha=0.7)
    
    ax3.set_xlabel('Error (m)', fontsize=11)
    ax3.set_ylabel('Density', fontsize=11)
    ax3.set_title('Error Distribution (Heavy-Tailed)', fontsize=12, fontweight='bold')
    ax3.legend(fontsize=9)
    ax3.grid(True, alpha=0.3)
    ax3.set_xlim(-2, 2)
    
    # 4. Outlier burst analysis
    ax4 = plt.subplot(2, 3, 4)
    
    # Identify burst patterns (consecutive outliers)
    burst_indicator = outlier_indices.astype(int)
    ax4.plot(time_steps, burst_indicator, 'r-', linewidth=2, drawstyle='steps-post')
    ax4.fill_between(time_steps, 0, burst_indicator, alpha=0.3, color='red', step='post')
    ax4.set_xlabel('Time (s)', fontsize=11)
    ax4.set_ylabel('Outlier Present', fontsize=11)
    ax4.set_title('Outlier Burst Patterns', fontsize=12, fontweight='bold')
    ax4.set_ylim(-0.1, 1.1)
    ax4.set_yticks([0, 1])
    ax4.set_yticklabels(['Normal', 'Outlier'])
    ax4.grid(True, alpha=0.3)
    
    # 5. X and Y position comparison
    ax5 = plt.subplot(2, 3, 5)
    ax5.plot(time_steps, true_path[:, 0], 'g-', linewidth=2, label='True X', alpha=0.7)
    ax5.plot(time_steps, noisy_measurements[:, 0], 'b.', markersize=3, alpha=0.5, label='Measured X')
    ax5.scatter(time_steps[outlier_indices], noisy_measurements[outlier_indices, 0], 
               c='red', s=40, marker='x', label='X Outliers', linewidths=2, zorder=5)
    ax5.set_xlabel('Time (s)', fontsize=11)
    ax5.set_ylabel('X Position (m)', fontsize=11)
    ax5.set_title('X Position: True vs Measured', fontsize=12, fontweight='bold')
    ax5.legend(fontsize=9)
    ax5.grid(True, alpha=0.3)
    
    # 6. Statistics summary (text)
    ax6 = plt.subplot(2, 3, 6)
    ax6.axis('off')
    
    # Calculate statistics
    num_outliers = np.sum(outlier_indices)
    outlier_percentage = (num_outliers / len(outlier_indices)) * 100
    mean_error = np.mean(errors)
    median_error = np.median(errors)
    max_error = np.max(errors)
    
    # Identify burst statistics
    bursts = []
    in_burst = False
    burst_length = 0
    for is_outlier in outlier_indices:
        if is_outlier:
            burst_length += 1
            in_burst = True
        else:
            if in_burst and burst_length > 0:
                bursts.append(burst_length)
            burst_length = 0
            in_burst = False
    if in_burst and burst_length > 0:
        bursts.append(burst_length)
    
    num_bursts = len([b for b in bursts if b > 1])
    avg_burst_length = np.mean([b for b in bursts if b > 1]) if num_bursts > 0 else 0
    max_burst_length = max(bursts) if bursts else 0
    
    stats_text = f"""
    ENVIRONMENT STATISTICS
    ═══════════════════════════════════
    
    Path Characteristics:
    • Total waypoints: {len(true_path)}
    • Duration: {time_steps[-1]:.1f} seconds
    • Path type: Zigzag (4 legs)
    
    Noise Characteristics:
    • Base noise (σ): {measurement_noise:.3f} m
    • Outlier probability: 25%
    • Outlier severity: 5× std
    
    Measurement Statistics:
    • Total outliers: {num_outliers} ({outlier_percentage:.1f}%)
    • Mean error: {mean_error:.3f} m
    • Median error: {median_error:.3f} m
    • Max error: {max_error:.3f} m
    
    Burst Pattern Analysis:
    • Number of bursts (>1): {num_bursts}
    • Avg burst length: {avg_burst_length:.1f} steps
    • Max burst length: {max_burst_length} steps
    
    Why Particle Filter Wins:
    • Heavy-tailed distribution violates
      Kalman Filter's Gaussian assumption
    • Outlier bursts cause KF to diverge
    • PF maintains multiple hypotheses
      and naturally handles non-Gaussian
      noise through resampling
    """
    
    ax6.text(0.1, 0.95, stats_text, transform=ax6.transAxes, 
            fontsize=10, verticalalignment='top', fontfamily='monospace',
            bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.3))
    
    plt.tight_layout()
    plt.savefig('nongaussian_environment_visualization.png', dpi=300, bbox_inches='tight')
    print("Saved visualization to 'nongaussian_environment_visualization.png'")
    plt.show()

if __name__ == "__main__":
    visualize_nongaussian_environment()
