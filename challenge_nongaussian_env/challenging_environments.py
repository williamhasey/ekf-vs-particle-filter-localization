#!/usr/bin/env python3

import numpy as np


def wrap_angle(theta):
    return ((theta + np.pi) % (2 * np.pi)) - np.pi


# ============================================================================
# SCENARIO 1: MULTIMODAL UNCERTAINTY - Symmetric Corridor
# ============================================================================

def generate_symmetric_corridor_path(step_size=0.1):
    #get a path that goes through a corridor that is symmetric on left and right
    #goes straight then turns which creates ambiguity
    path = []
    x, y, theta = 0.0, 0.0, 0.0
    
    #segment 1: straight (ambiguous)
    for i in range(30):
        path.append((round(x, 3), round(y, 3), round(theta, 3)))
        x += step_size * np.cos(theta)
        y += step_size * np.sin(theta)
    
    #segment 2: turn right
    turn_rate = -np.pi / 40
    for i in range(40):
        path.append((round(x, 3), round(y, 3), round(theta, 3)))
        theta = wrap_angle(theta + turn_rate)
        x += step_size * np.cos(theta)
        y += step_size * np.sin(theta)
    
    #segment 3: continue straight
    for i in range(30):
        path.append((round(x, 3), round(y, 3), round(theta, 3)))
        x += step_size * np.cos(theta)
        y += step_size * np.sin(theta)
    
    return path


def add_multimodal_noise(path, pos_std=0.15, yaw_std=0.15, rng=None):
    #Args:
    #    path: Clean path
    #    pos_std: Position noise std
    #    yaw_std: Yaw noise std
    #    rng: Random number generator
    if rng is None:
        rng = np.random.default_rng()
    
    noisy_path = []
    
    for i, (x, y, theta) in enumerate(path):
        #higher noise at beginning to create ambiguity
        if i < 30:
            scale = 2.0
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
    #Args:
    #    step_size: Distance per step
    #    num_turns: Number of complete rotations
    path = []
    x, y, theta = 0.0, 0.0, 0.0
    
    total_steps = int(num_turns * 2 * np.pi / 0.1)
    
    for i in range(total_steps):
        path.append((round(x, 3), round(y, 3), round(theta, 3)))
        
        #spiral params: radius decreases as we spiral inward
        t = i / total_steps
        radius = 2.0 * (1.0 - 0.7 * t)
        
        # Angular velocity increases as radius decreases (tighter turns)
        angular_velocity = 0.1 * (1.0 + t)
        
        theta = wrap_angle(theta + angular_velocity)
        x += step_size * np.cos(theta)
        y += step_size * np.sin(theta)
    
    return path


def add_gaussian_noise(path, pos_std=0.12, yaw_std=0.12, rng=None):
    #Args:
    #    path: Clean path
    #    pos_std: Position noise std
    #    yaw_std: Yaw noise std
    #    rng: Random number generator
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
def generate_zigzag_path(step_size=0.1, num_segments=6):
    #Args:
    #    step_size: Distance per step
    #    num_segments: Number of straight segments
    path = []
    x, y, theta = 0.0, 0.0, 0.0
    segment_length = 20
    
    for seg in range(num_segments):
        #straight segment
        for i in range(segment_length):
            path.append((round(x, 3), round(y, 3), round(theta, 3)))
            x += step_size * np.cos(theta)
            y += step_size * np.sin(theta)
        
        #turn (alternate left and right)
        turn_angle = np.pi / 3 if seg % 2 == 0 else -np.pi / 3
        turn_steps = 15
        for i in range(turn_steps):
            path.append((round(x, 3), round(y, 3), round(theta, 3)))
            theta = wrap_angle(theta + turn_angle / turn_steps)
            x += step_size * np.cos(theta)
            y += step_size * np.sin(theta)
    
    #final straight segment
    for i in range(segment_length):
        path.append((round(x, 3), round(y, 3), round(theta, 3)))
        x += step_size * np.cos(theta)
        y += step_size * np.sin(theta)
    
    return path


def add_heavy_tailed_noise(path, pos_std=0.12, yaw_std=0.12, outlier_prob=0.25, rng=None):
    #Args:
    #    path: Clean path
    #    pos_std: Base position noise std
    #    yaw_std: Base yaw noise std
    #    outlier_prob: Probability of outlier measurement (default 0.25 = 25%)
    #    rng: Random number generator
    if rng is None:
        rng = np.random.default_rng()
    
    noisy_path = []
    in_outlier_burst = False
    burst_remaining = 0
    
    for i, (x, y, theta) in enumerate(path):
        #create bursts of outliers (simulates prolonged gps multipath or sensor malfunction)
        if not in_outlier_burst and rng.random() < 0.05:
            in_outlier_burst = True
            burst_remaining = rng.integers(3, 8)
        
        if in_outlier_burst:
            is_outlier = True
            burst_remaining -= 1
            if burst_remaining <= 0:
                in_outlier_burst = False
        else:
            is_outlier = rng.random() < outlier_prob
        
        if is_outlier:
            #large outlier from cauchy distribution (heavy tails)
            noise_x = rng.standard_cauchy() * pos_std * 5
            noise_y = rng.standard_cauchy() * pos_std * 5
            noise_theta = rng.standard_cauchy() * yaw_std * 5
            
            noise_x = np.clip(noise_x, -2.0, 2.0)
            noise_y = np.clip(noise_y, -2.0, 2.0)
            noise_theta = np.clip(noise_theta, -1.5, 1.5)
        else:
            noise_x = rng.normal(0, pos_std)
            noise_y = rng.normal(0, pos_std)
            noise_theta = rng.normal(0, yaw_std)
        
        x_noisy = x + noise_x
        y_noisy = y + noise_y
        theta_noisy = wrap_angle(theta + noise_theta)
        
        noisy_path.append((round(x_noisy, 3), round(y_noisy, 3), round(theta_noisy, 3)))
    
    return noisy_path
def main():
    print("="*70)
    print("CHALLENGING ENVIRONMENTS FOR FILTER TESTING")
    print("="*70)
    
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
