#!/usr/bin/env python3
"""
filters.py: Implementation of Kalman Filter and Particle Filter for robot localization.

Both filters estimate the robot's pose (x, y, theta) given:
- Noisy measurements from sensors
- Motion model (from planned path)
"""

import numpy as np
import math


def wrap_angle(theta):
    """Wrap angle to [-pi, pi]."""
    return ((theta + math.pi) % (2 * math.pi)) - math.pi


class KalmanFilter:
    """
    Extended Kalman Filter for SE(2) robot pose estimation.
    
    State: [x, y, theta]
    
    Process model: x(t) = x(t-1) + motion + process_noise
    Measurement model: z(t) = x(t) + measurement_noise
    """
    
    def __init__(self, initial_state, process_noise_std=0.05, measurement_noise_std=0.12):
        """
        Initialize Kalman Filter.
        
        Args:
            initial_state: Initial pose estimate (x, y, theta)
            process_noise_std: Standard deviation of process noise
            measurement_noise_std: Standard deviation of measurement noise
        """
        # State mean [x, y, theta]
        self.state = np.array(initial_state, dtype=float)
        
        # State covariance matrix (3x3)
        self.P = np.eye(3) * 0.1
        
        # Process noise covariance
        self.Q = np.eye(3) * (process_noise_std ** 2)
        
        # Measurement noise covariance
        self.R = np.eye(3) * (measurement_noise_std ** 2)
        
        # State transition matrix (identity for our model)
        self.F = np.eye(3)
        
        # Measurement matrix (identity - we measure x, y, theta directly)
        self.H = np.eye(3)
        
        # History
        self.history = [tuple(self.state)]
    
    def predict(self, control_input):
        """
        Prediction step based on control input (motion).
        
        Args:
            control_input: Expected motion (dx, dy, dtheta)
        """
        # State prediction: x_pred = x + control_input
        self.state = self.state + np.array(control_input, dtype=float)
        self.state[2] = wrap_angle(self.state[2])
        
        # Covariance prediction: P = F*P*F^T + Q
        self.P = self.F @ self.P @ self.F.T + self.Q
    
    def update(self, measurement):
        """
        Update step based on sensor measurement.
        
        Args:
            measurement: Sensor measurement (x_measured, y_measured, theta_measured)
        """
        z = np.array(measurement, dtype=float)
        z[2] = wrap_angle(z[2])
        
        # Innovation: y = z - H*x
        y = z - self.H @ self.state
        y[2] = wrap_angle(y[2])  # Handle angle wraparound
        
        # Innovation covariance: S = H*P*H^T + R
        S = self.H @ self.P @ self.H.T + self.R
        
        # Kalman gain: K = P*H^T*S^-1
        K = self.P @ self.H.T @ np.linalg.inv(S)
        
        # State update: x = x + K*y
        self.state = self.state + K @ y
        self.state[2] = wrap_angle(self.state[2])
        
        # Covariance update: P = (I - K*H)*P
        I = np.eye(3)
        self.P = (I - K @ self.H) @ self.P
        
        # Store history
        self.history.append(tuple(self.state))
    
    def get_state(self):
        """Return current state estimate."""
        return tuple(self.state)
    
    def get_history(self):
        """Return history of state estimates."""
        return self.history


class ParticleFilter:
    """
    Particle Filter for SE(2) robot pose estimation.
    
    Uses a set of particles (samples) to represent the belief distribution.
    """
    
    def __init__(self, initial_state, num_particles=1000, 
                 process_noise_std=0.05, measurement_noise_std=0.12):
        """
        Initialize Particle Filter.
        
        Args:
            initial_state: Initial pose estimate (x, y, theta)
            num_particles: Number of particles to use
            process_noise_std: Standard deviation of process noise
            measurement_noise_std: Standard deviation of measurement noise
        """
        self.num_particles = num_particles
        self.process_noise_std = process_noise_std
        self.measurement_noise_std = measurement_noise_std
        
        # Initialize particles around initial state
        self.particles = np.zeros((num_particles, 3))
        for i in range(num_particles):
            self.particles[i] = np.array(initial_state) + \
                np.random.normal(0, 0.1, 3)
            self.particles[i, 2] = wrap_angle(self.particles[i, 2])
        
        # Uniform weights initially
        self.weights = np.ones(num_particles) / num_particles
        
        # History
        self.history = [initial_state]
    
    def predict(self, control_input):
        """
        Prediction step: move particles according to control input + noise.
        
        Args:
            control_input: Expected motion (dx, dy, dtheta)
        """
        control = np.array(control_input, dtype=float)
        
        # Add process noise to each particle
        for i in range(self.num_particles):
            noise = np.random.normal(0, self.process_noise_std, 3)
            self.particles[i] += control + noise
            self.particles[i, 2] = wrap_angle(self.particles[i, 2])
    
    def update(self, measurement):
        """
        Update step: weight particles based on measurement likelihood.
        
        Args:
            measurement: Sensor measurement (x_measured, y_measured, theta_measured)
        """
        z = np.array(measurement, dtype=float)
        z[2] = wrap_angle(z[2])
        
        # Update weights based on Gaussian likelihood
        for i in range(self.num_particles):
            # Compute distance between particle and measurement
            diff = self.particles[i] - z
            diff[2] = wrap_angle(diff[2])  # Handle angle wraparound
            
            # Gaussian likelihood
            dist_sq = np.sum(diff ** 2)
            self.weights[i] = np.exp(-dist_sq / (2 * self.measurement_noise_std ** 2))
        
        # Normalize weights
        weight_sum = np.sum(self.weights)
        if weight_sum > 0:
            self.weights /= weight_sum
        else:
            # If all weights are zero, reset to uniform
            self.weights = np.ones(self.num_particles) / self.num_particles
        
        # Resample particles (systematic resampling)
        self._resample()
        
        # Store current estimate in history
        self.history.append(self.get_state())
    
    def _resample(self):
        """Systematic resampling to avoid particle degeneracy."""
        # Compute effective sample size
        n_eff = 1.0 / np.sum(self.weights ** 2)
        
        # Only resample if effective sample size is too small
        if n_eff < self.num_particles / 2:
            indices = np.random.choice(
                self.num_particles, 
                self.num_particles, 
                p=self.weights
            )
            self.particles = self.particles[indices]
            self.weights = np.ones(self.num_particles) / self.num_particles
    
    def get_state(self):
        """Return weighted mean of particles as state estimate."""
        # Weighted mean for x and y
        x = np.sum(self.weights * self.particles[:, 0])
        y = np.sum(self.weights * self.particles[:, 1])
        
        # Weighted circular mean for theta
        sin_sum = np.sum(self.weights * np.sin(self.particles[:, 2]))
        cos_sum = np.sum(self.weights * np.cos(self.particles[:, 2]))
        theta = np.arctan2(sin_sum, cos_sum)
        
        return (float(x), float(y), float(theta))
    
    def get_history(self):
        """Return history of state estimates."""
        return self.history
    
    def get_particles(self):
        """Return current particles and weights."""
        return self.particles.copy(), self.weights.copy()


def run_kalman_filter(true_path, noisy_measurements, initial_state=None):
    """
    Run Kalman Filter on a sequence of measurements.
    
    Args:
        true_path: List of true poses [(x, y, theta), ...]
        noisy_measurements: List of noisy measurements [(x, y, theta), ...]
        initial_state: Initial state estimate (if None, uses first measurement)
    
    Returns:
        List of filtered state estimates
    """
    if not noisy_measurements:
        return []
    
    if initial_state is None:
        initial_state = noisy_measurements[0]
    
    kf = KalmanFilter(initial_state)
    
    for i in range(1, len(noisy_measurements)):
        # Compute control input from true path
        if i < len(true_path):
            control = (
                true_path[i][0] - true_path[i-1][0],
                true_path[i][1] - true_path[i-1][1],
                wrap_angle(true_path[i][2] - true_path[i-1][2])
            )
        else:
            control = (0, 0, 0)
        
        kf.predict(control)
        kf.update(noisy_measurements[i])
    
    return kf.get_history()


def run_particle_filter(true_path, noisy_measurements, initial_state=None, num_particles=1000):
    """
    Run Particle Filter on a sequence of measurements.
    
    Args:
        true_path: List of true poses [(x, y, theta), ...]
        noisy_measurements: List of noisy measurements [(x, y, theta), ...]
        initial_state: Initial state estimate (if None, uses first measurement)
        num_particles: Number of particles to use
    
    Returns:
        List of filtered state estimates
    """
    if not noisy_measurements:
        return []
    
    if initial_state is None:
        initial_state = noisy_measurements[0]
    
    pf = ParticleFilter(initial_state, num_particles=num_particles)
    
    for i in range(1, len(noisy_measurements)):
        # Compute control input from true path
        if i < len(true_path):
            control = (
                true_path[i][0] - true_path[i-1][0],
                true_path[i][1] - true_path[i-1][1],
                wrap_angle(true_path[i][2] - true_path[i-1][2])
            )
        else:
            control = (0, 0, 0)
        
        pf.predict(control)
        pf.update(noisy_measurements[i])
    
    return pf.get_history()


if __name__ == '__main__':
    # Simple test
    print("Testing Kalman Filter and Particle Filter")
    print("=" * 60)
    
    # Create a simple test path
    true_path = [
        (0.0, 0.0, 0.0),
        (0.1, 0.0, 0.0),
        (0.2, 0.0, 0.0),
        (0.3, 0.1, 0.1),
        (0.4, 0.2, 0.2),
    ]
    
    # Add noise
    noisy = []
    for point in true_path:
        noise = np.random.normal(0, 0.1, 3)
        noisy.append((
            point[0] + noise[0],
            point[1] + noise[1],
            wrap_angle(point[2] + noise[2])
        ))
    
    print("True path (first 3 points):")
    for i, p in enumerate(true_path[:3]):
        print(f"  [{i}] ({p[0]:.3f}, {p[1]:.3f}, {p[2]:.3f})")
    
    print("\nNoisy measurements (first 3 points):")
    for i, p in enumerate(noisy[:3]):
        print(f"  [{i}] ({p[0]:.3f}, {p[1]:.3f}, {p[2]:.3f})")
    
    # Run Kalman Filter
    kf_estimates = run_kalman_filter(true_path, noisy)
    print("\nKalman Filter estimates (first 3 points):")
    for i, p in enumerate(kf_estimates[:3]):
        print(f"  [{i}] ({p[0]:.3f}, {p[1]:.3f}, {p[2]:.3f})")
    
    # Run Particle Filter
    pf_estimates = run_particle_filter(true_path, noisy, num_particles=500)
    print("\nParticle Filter estimates (first 3 points):")
    for i, p in enumerate(pf_estimates[:3]):
        print(f"  [{i}] ({p[0]:.3f}, {p[1]:.3f}, {p[2]:.3f})")
    
    print("\n" + "=" * 60)
    print("Test complete!")
