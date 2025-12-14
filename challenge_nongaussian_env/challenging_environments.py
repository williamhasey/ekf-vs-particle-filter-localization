#!/usr/bin/env python3
"""
challenging_environments.py: Three scenarios where Particle Filters outperform Kalman Filters

1. Multimodal Uncertainty: Symmetric corridor with ambiguous position
2. Highly Nonlinear Dynamics: Spiral path with strong position-orientation coupling
3. Non-Gaussian Noise: Path with heavy-tailed (Cauchy) measurement noise
"""

import numpy as np


def wrap_angle(theta):
    """Wrap angle to [-pi, pi]"""
    return ((theta + np.pi) % (2 * np.pi)) - np.pi


# ============================================================================
# SCENARIO 1: MULTIMODAL UNCERTAINTY - Symmetric Corridor
# ============================================================================

def generate_symmetric_corridor_path(step_size=0.1):
    """
    Generate a path through a symmetric corridor where the robot starts
    in the middle and could be going either direction (ambiguity).
    
    The path goes straight, then turns, creating initial multimodal uncertainty.
    
    Returns:
        List of (x, y, theta) tuples
    """
    path = []
    
    # Start in middle of symmetric corridor
    x, y, theta = 0.0, 0.0, 0.0
    
    # Segment 1: Go straight (ambiguous - could be +x or -x direction)
    for i in range(30):
        path.append((round(x, 3), round(y, 3), round(theta, 3)))
        x += step_size * np.cos(theta)
        y += step_size * np.sin(theta)
    
    # Segment 2: Turn right (resolves ambiguity)
    turn_rate = -np.pi / 40  # Turn right over 40 steps
    for i in range(40):
        path.append((round(x, 3), round(y, 3), round(theta, 3)))
        theta = wrap_angle(theta + turn_rate)
        x += step_size * np.cos(theta)
        y += step_size * np.sin(theta)
    
    # Segment 3: Continue straight
    for i in range(30):
        path.append((round(x, 3), round(y, 3), round(theta, 3)))
        x += step_size * np.cos(theta)
        y += step_size * np.sin(theta)
    
    return path


def add_multimodal_noise(path, pos_std=0.15, yaw_std=0.15, rng=None):
    """
    Add noise that creates multimodal uncertainty at the start.
    Initial measurements are ambiguous about direction.
    
    Args:
        path: Clean path
        pos_std: Position noise std
        yaw_std: Yaw noise std
        rng: Random number generator
        
    Returns:
        Noisy measurements
    """
    if rng is None:
        rng = np.random.default_rng()
    
    noisy_path = []
    
    for i, (x, y, theta) in enumerate(path):
        # Higher noise at the beginning to create ambiguity
        if i < 30:
            scale = 2.0  # Double noise in ambiguous region
        else:
            scale = 1.0
        
        noise_x = rng.normal(0, pos_std * scale)
        noise_y = rng.normal(0, pos_std * scale)
        noise_theta = rng.normal(0, yaw_std * scale)
        
        x_noisy = x + noise_x
        y_noisy = y + noise_y
        theta_noisy = wrap_angle(theta + noise_theta)
        
        noisy_path.append((round(x_noisy, 3), round(y_noisy, 3), round(theta_noisy, 3)))
    
    return noisy_path


# ============================================================================
# SCENARIO 2: HIGHLY NONLINEAR DYNAMICS - Spiral Path
# ============================================================================

def generate_spiral_path(step_size=0.1, num_turns=2):
    """
    Generate a spiral path with strong position-orientation coupling.
    The robot moves in a tightening spiral, creating highly nonlinear dynamics.
    
    Args:
        step_size: Distance per step
        num_turns: Number of complete rotations
        
    Returns:
        List of (x, y, theta) tuples
    """
    path = []
    
    # Start at origin
    x, y, theta = 0.0, 0.0, 0.0
    
    total_steps = int(num_turns * 2 * np.pi / 0.1)  # About 125 steps per turn
    
    for i in range(total_steps):
        path.append((round(x, 3), round(y, 3), round(theta, 3)))
        
        # Spiral parameters: radius decreases as we spiral inward
        t = i / total_steps
        radius = 2.0 * (1.0 - 0.7 * t)  # Radius from 2.0 to 0.6
        
        # Angular velocity increases as radius decreases (tighter turns)
        angular_velocity = 0.1 * (1.0 + t)
        
        # Update orientation (nonlinear coupling)
        theta = wrap_angle(theta + angular_velocity)
        
        # Update position (moving along spiral)
        # Velocity tangent to spiral
        x += step_size * np.cos(theta)
        y += step_size * np.sin(theta)
    
    return path


def add_gaussian_noise(path, pos_std=0.12, yaw_std=0.12, rng=None):
    """
    Add standard Gaussian noise to path.
    
    Args:
        path: Clean path
        pos_std: Position noise std
        yaw_std: Yaw noise std
        rng: Random number generator
        
    Returns:
        Noisy measurements
    """
    if rng is None:
        rng = np.random.default_rng()
    
    noisy_path = []
    
    for x, y, theta in path:
        noise_x = rng.normal(0, pos_std)
        noise_y = rng.normal(0, pos_std)
        noise_theta = rng.normal(0, yaw_std)
        
        x_noisy = x + noise_x
        y_noisy = y + noise_y
        theta_noisy = wrap_angle(theta + noise_theta)
        
        noisy_path.append((round(x_noisy, 3), round(y_noisy, 3), round(theta_noisy, 3)))
    
    return noisy_path


# ============================================================================
# SCENARIO 3: NON-GAUSSIAN NOISE - Heavy-Tailed Distribution
# ============================================================================

def generate_zigzag_path(step_size=0.1, num_segments=6):
    """
    Generate a zigzag path with alternating straight segments and turns.
    Simple dynamics but will be tested with non-Gaussian noise.
    
    Args:
        step_size: Distance per step
        num_segments: Number of straight segments
        
    Returns:
        List of (x, y, theta) tuples
    """
    path = []
    
    x, y, theta = 0.0, 0.0, 0.0
    segment_length = 20  # steps per segment
    
    for seg in range(num_segments):
        # Straight segment
        for i in range(segment_length):
            path.append((round(x, 3), round(y, 3), round(theta, 3)))
            x += step_size * np.cos(theta)
            y += step_size * np.sin(theta)
        
        # Turn (alternate left and right)
        turn_angle = np.pi / 3 if seg % 2 == 0 else -np.pi / 3  # 60 degrees
        turn_steps = 15
        for i in range(turn_steps):
            path.append((round(x, 3), round(y, 3), round(theta, 3)))
            theta = wrap_angle(theta + turn_angle / turn_steps)
            x += step_size * np.cos(theta)
            y += step_size * np.sin(theta)
    
    # Final straight segment
    for i in range(segment_length):
        path.append((round(x, 3), round(y, 3), round(theta, 3)))
        x += step_size * np.cos(theta)
        y += step_size * np.sin(theta)
    
    return path


def add_heavy_tailed_noise(path, pos_std=0.12, yaw_std=0.12, outlier_prob=0.25, rng=None):
    """
    Add heavy-tailed (Cauchy-like) noise with occasional large outliers.
    This violates the Gaussian assumption of Kalman Filter.
    
    Args:
        path: Clean path
        pos_std: Base position noise std
        yaw_std: Base yaw noise std
        outlier_prob: Probability of outlier measurement (default 0.25 = 25%)
        rng: Random number generator
        
    Returns:
        Noisy measurements
    """
    if rng is None:
        rng = np.random.default_rng()
    
    noisy_path = []
    in_outlier_burst = False
    burst_remaining = 0
    
    for i, (x, y, theta) in enumerate(path):
        # Create bursts of outliers (simulates prolonged GPS multipath or sensor malfunction)
        if not in_outlier_burst and rng.random() < 0.05:  # 5% chance to start burst
            in_outlier_burst = True
            burst_remaining = rng.integers(3, 8)  # Burst of 3-7 outliers
        
        if in_outlier_burst:
            is_outlier = True
            burst_remaining -= 1
            if burst_remaining <= 0:
                in_outlier_burst = False
        else:
            is_outlier = rng.random() < outlier_prob
        
        # With some probability, add large outlier (simulates GPS multipath, sensor glitch)
        if is_outlier:
            # Large outlier from Cauchy distribution (heavy tails)
            noise_x = rng.standard_cauchy() * pos_std * 5
            noise_y = rng.standard_cauchy() * pos_std * 5
            noise_theta = rng.standard_cauchy() * yaw_std * 5
            
            # Clip extreme values but allow larger deviations
            noise_x = np.clip(noise_x, -2.0, 2.0)
            noise_y = np.clip(noise_y, -2.0, 2.0)
            noise_theta = np.clip(noise_theta, -1.5, 1.5)
        else:
            # Normal Gaussian noise
            noise_x = rng.normal(0, pos_std)
            noise_y = rng.normal(0, pos_std)
            noise_theta = rng.normal(0, yaw_std)
        
        x_noisy = x + noise_x
        y_noisy = y + noise_y
        theta_noisy = wrap_angle(theta + noise_theta)
        
        noisy_path.append((round(x_noisy, 3), round(y_noisy, 3), round(theta_noisy, 3)))
    
    return noisy_path


# ============================================================================
# Main function for testing
# ============================================================================

def main():
    """Test path generation functions"""
    print("="*70)
    print("CHALLENGING ENVIRONMENTS FOR FILTER TESTING")
    print("="*70)
    
    # Test each scenario
    rng = np.random.default_rng(42)
    
    print("\n1. Multimodal Uncertainty (Symmetric Corridor)")
    path1 = generate_symmetric_corridor_path()
    noisy1 = add_multimodal_noise(path1, rng=rng)
    print(f"   Generated {len(path1)} waypoints")
    print(f"   First 3 clean: {path1[:3]}")
    print(f"   First 3 noisy: {noisy1[:3]}")
    
    print("\n2. Highly Nonlinear Dynamics (Spiral)")
    path2 = generate_spiral_path(num_turns=2)
    noisy2 = add_gaussian_noise(path2, rng=rng)
    print(f"   Generated {len(path2)} waypoints")
    print(f"   First 3 clean: {path2[:3]}")
    print(f"   First 3 noisy: {noisy2[:3]}")
    
    print("\n3. Non-Gaussian Noise (Zigzag with outliers)")
    path3 = generate_zigzag_path(num_segments=6)
    noisy3 = add_heavy_tailed_noise(path3, outlier_prob=0.25, rng=rng)
    print(f"   Generated {len(path3)} waypoints")
    print(f"   First 3 clean: {path3[:3]}")
    print(f"   First 3 noisy: {noisy3[:3]}")
    
    print("\n" + "="*70)
    print("All environments generated successfully!")
    print("="*70)


if __name__ == '__main__':
    main()
