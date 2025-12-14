#!/usr/bin/env python3
"""
Generate a simple path for the T-hallway environment.
Creates waypoints from start (0, -5, 0) to intermediate (0, 2, 0) to goal (-3.5, 2, 0).
"""

import numpy as np
import matplotlib.pyplot as plt

#Generates a path for the T-hallway environment that is straight with an intermediate goal so that
#the robot goes up the hallway and then turns left. This should allow the difference in the kalman
#filter results to be more pronounced from the particle filter.
#To use the interface, just run generate_t_hallway_path_noisy() to get a noisy path and
# generate_t_hallway_path() to get the clean path. 


# Noise parameters (same as getPath.py)
POS_STD = 0.12
YAW_STD = 0.12


def wrap_angle(theta):
    """Wrap angle to [-pi, pi]"""
    return ((theta + np.pi) % (2 * np.pi)) - np.pi


def noisy_measurement_from_pose(pose, pos_std=POS_STD, yaw_std=0.0, rng=None, add_theta_noise=False):
    """Return a noisy measurement for an arbitrary pose (x,y,theta).

    By default this adds noise only to x and y (theta is left unchanged and wrapped).
    Set `add_theta_noise=True` and provide a non-zero `yaw_std` to also perturb theta.

    Returns a 3-tuple (x_noisy, y_noisy, theta_noisy) with theta wrapped into [-pi, pi].
    """
    if rng is None:
        rng = np.random.default_rng()

    x, y, theta = float(pose[0]), float(pose[1]), float(pose[2])

    # noise for x,y
    noise_xy = rng.normal(loc=0.0, scale=np.array([pos_std, pos_std]))
    x_noisy = x + noise_xy[0]
    y_noisy = y + noise_xy[1]

    if add_theta_noise and yaw_std is not None and yaw_std > 0.0:
        theta_noise = float(rng.normal(loc=0.0, scale=yaw_std))
        theta_noisy = wrap_angle(theta + theta_noise)
    else:
        theta_noisy = wrap_angle(theta)

    # rounding for readability / consistency with discretized nodes
    return (round(x_noisy, 3), round(y_noisy, 3), round(theta_noisy, 3))


def generate_t_hallway_path(start_config=(0.0, -5.0, 0.0), 
                             intermediate_config=(0.0, 2.0, 0.0),
                             goal_config=(-3.5, 2.0, 0.0),
                             step_size=0.1):
    """
    Generate a path from start to goal through an intermediate waypoint.
    
    Args:
        start_config: (x, y, theta) starting configuration
        intermediate_config: (x, y, theta) intermediate waypoint
        goal_config: (x, y, theta) goal configuration
        step_size: distance between waypoints
        
    Returns:
        List of (x, y, theta) tuples representing the path
    """
    path = []
    
    # Segment 1: Start to intermediate
    x1, y1, theta1 = start_config
    x2, y2, theta2 = intermediate_config
    
    distance = np.sqrt((x2 - x1)**2 + (y2 - y1)**2)
    num_steps = int(distance / step_size)
    
    for i in range(num_steps + 1):
        t = i / num_steps if num_steps > 0 else 1.0
        x = x1 + t * (x2 - x1)
        y = y1 + t * (y2 - y1)
        theta = theta1 + t * (theta2 - theta1)
        # Wrap theta to [-pi, pi]
        theta = (theta + np.pi) % (2 * np.pi) - np.pi
        path.append((round(x, 3), round(y, 3), round(theta, 3)))
    
    # Segment 2: Intermediate to goal
    x1, y1, theta1 = intermediate_config
    x2, y2, theta2 = goal_config
    
    distance = np.sqrt((x2 - x1)**2 + (y2 - y1)**2)
    num_steps = int(distance / step_size)
    
    for i in range(1, num_steps + 1):  # Start at 1 to avoid duplicate waypoint
        t = i / num_steps if num_steps > 0 else 1.0
        x = x1 + t * (x2 - x1)
        y = y1 + t * (y2 - y1)
        theta = theta1 + t * (theta2 - theta1)
        # Wrap theta to [-pi, pi]
        theta = (theta + np.pi) % (2 * np.pi) - np.pi
        path.append((round(x, 3), round(y, 3), round(theta, 3)))
    
    return path


def generate_t_hallway_path_noisy(path, pos_std=POS_STD, yaw_std=YAW_STD, add_theta_noise=True, rng=None):
    """
    Add noise to an existing path.
    
    Args:
        path: List of (x, y, theta) tuples representing the clean path
        pos_std: standard deviation for position noise
        yaw_std: standard deviation for yaw noise
        add_theta_noise: whether to add noise to theta
        rng: numpy random generator (creates new one if None)
        
    Returns:
        List of (x, y, theta) tuples representing the noisy path measurements
    """
    if rng is None:
        rng = np.random.default_rng()
    
    # Apply noise to each waypoint
    noisy_path = [noisy_measurement_from_pose(node, pos_std=pos_std, yaw_std=yaw_std, 
                                               rng=rng, add_theta_noise=add_theta_noise) 
                  for node in path]
    
    return noisy_path


def main():
    # Generate path
    start = (0.0, -5.0, 0.0)
    intermediate = (0.0, 2.0, 0.0)
    goal = (-3.5, 2.0, 0.0)
    
    path = generate_t_hallway_path(start, intermediate, goal, step_size=0.1)
    
    # Generate noisy path measurements
    noisy_path = generate_t_hallway_path_noisy(path)

    
    print(f"\nPath saved to t_hallway_path.txt")
    
    # Plot the path using matplotlib (same style as run_planner.py plotPaths)
    path_x = [node[0] for node in path]
    path_y = [node[1] for node in path]
    noisy_x = [node[0] for node in noisy_path]
    noisy_y = [node[1] for node in noisy_path]
    
    plt.figure(figsize=(10, 8))
    plt.plot(path_x, path_y, '-o', label='True path', linewidth=2, markersize=6, alpha=0.9)
    plt.plot(noisy_x, noisy_y, 'x', label='Sensor measurements', linewidth=1.5, markersize=5, alpha=0.9)
    
    # Plot start
    plt.plot(start[0], start[1], 'go', markersize=12, label='Start', zorder=5)
    
    # Plot intermediate
    plt.plot(intermediate[0], intermediate[1], 'bs', markersize=10, label='Intermediate', zorder=5)
    
    # Plot goal
    plt.plot(goal[0], goal[1], 'r*', markersize=15, label='Goal', zorder=5)
    
    plt.xlabel('x [m]', fontsize=12)
    plt.ylabel('y [m]', fontsize=12)
    plt.title('T-Hallway - Path vs Noisy Measurements', fontsize=14)
    plt.axis('equal')
    plt.grid(True, alpha=0.3)
    plt.legend(loc='best')
    plt.tight_layout()
    plt.savefig("generated_t_hallway_paths.png", dpi=100)
    print("Saved plot to generated_t_hallway_paths.png")
    plt.close()
    
    return path, noisy_path


if __name__ == '__main__':
    path = main()
