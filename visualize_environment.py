#!/usr/bin/env python3
"""
visualize_environment.py: Simple script to load and visually inspect an environment with PyBullet.
"""

import os
import sys

# Set working directory to script location for proper file path resolution
script_dir = os.path.dirname(os.path.abspath(__file__))
os.chdir(script_dir)

from utils import load_env
from pybullet_tools.utils import connect, disconnect, wait_if_gui


def visualize_env(env_file):
    """Load and visualize an environment in PyBullet.
    
    Args:
        env_file: Path to the JSON environment file (e.g., 'pr2doorway.json')
    """
    # Initialize PyBullet with GUI
    print(f"[Visualizer] Loading PyBullet with GUI...")
    connect(use_gui=True)
    
    # Load environment
    print(f"[Visualizer] Loading environment: {env_file}")
    robots, obstacles = load_env(env_file)
    
    # Print environment info
    print(f"[Visualizer] Environment loaded successfully!")
    print(f"[Visualizer] Robots: {list(robots.keys())}")
    print(f"[Visualizer] Obstacles: {list(obstacles.keys())}")
    print(f"[Visualizer] You can now inspect the environment in the PyBullet window.")
    print(f"[Visualizer] Close the window to exit.")
    
    # Keep graphics window open
    wait_if_gui()
    
    # Disconnect
    print(f"[Visualizer] Disconnecting from PyBullet...")
    disconnect()


def main():
    """Main function to parse arguments and visualize environment."""
    if len(sys.argv) < 2:
        print("Usage: python visualize_environment.py <env_file>")
        print("\nExamples:")
        print("  python visualize_environment.py pr2doorway.json")
        print("  python visualize_environment.py pr2table.json")
        print("  python visualize_environment.py pr2_square_obstacle.json")
        sys.exit(1)
    
    env_file = sys.argv[1]
    visualize_env(env_file)


if __name__ == '__main__':
    main()
