#!/usr/bin/env python3
"""
run_planner.py: Example runner that calls plan_with_astar from getPath.py
and outputs detailed results.
"""

import sys
import os
import matplotlib.pyplot as plt
import numpy as np
from getPath import plan_with_astar, compute_path_cost


def format_config(config):
    """Format a config tuple as a readable string."""
    return f"({config[0]:.3f}, {config[1]:.3f}, {config[2]:.3f})"


def plotPaths(path, noisy, title, fileName, start_config=None, goal_config=None, ):
    """Plot clean path and noisy path with start and goal markers.
    
    Args:
        path: List of (x, y, theta) tuples representing the clean path.
        noisy: List of (x, y, theta) tuples representing noisy measurements.
        title: Title for the plot.
        start_config: Optional (x, y, theta) start configuration to mark.
        goal_config: Optional (x, y, theta) goal configuration to mark.
    """
    plt.figure(figsize=(10, 8))

    path_x = [node[0] for node in path]
    path_y = [node[1] for node in path]
    noisy_x = [node[0] for node in noisy]
    noisy_y = [node[1] for node in noisy]

    plt.plot(path_x, path_y, '-o', label='True path', linewidth=2, markersize=6, alpha=0.9)
    plt.plot(noisy_x, noisy_y, 'x', label='Sensor measurements', linewidth=1.5, markersize=5, alpha=0.9)
    
    # Plot start config if provided
    if start_config:
        plt.plot(start_config[0], start_config[1], 'go', markersize=12, label='Start', zorder=5)
    
    # Plot goal config if provided
    if goal_config:
        plt.plot(goal_config[0], goal_config[1], 'r*', markersize=15, label='Goal', zorder=5)
    
    # Plot path end config
    # if path:
    #     plt.plot(path[-1][0], path[-1][1], 'bs', markersize=10, label='Path End', zorder=5, alpha=0.2)
    
    plt.xlabel('x [m]', fontsize=12)
    plt.ylabel('y [m]', fontsize=12)
    plt.title(title, fontsize=14)
    plt.axis('equal')
    plt.grid(True, alpha=0.3)
    plt.legend(loc='best')
    plt.tight_layout()
    plt.savefig(fileName + ".png", dpi=100)
    print("Saved plot to path_plot.png")
    plt.close()


def main():


    print("=" * 70)
    print("A* Path Planner Runner")
    print("=" * 70)

    # Example 1: Default doorway environment
    print("\n[Example 1] Running A* on PR2 doorway environment")
    print("-" * 70)

    res = plan_with_astar(
        env_file='pr2doorway.json',
        robot_key='pr2',
        goal_config=(2.6, -1.3, -1.5708),  # ~-pi/2
        dx=0.1,
        dy=0.1,
        dtheta=0.7854,  # pi/4
        variant='8',
        max_iter=100000,
        heuristic_scale=2.0,
        goal_tolerance=0.5,
        use_gui=False,  # Set to True if you want GUI
        add_theta_noise=True, #set to False to remove theta noise
    )

    path = res['path']
    print(f"Start config:        {format_config(res['start_config'])}")
    print(f"Goal config:         {format_config(res['goal_config'])}")
    print(f"Path found:          {len(path) > 0}")
    print(f"Path length:         {len(path)} nodes")
    if path:
        print(f"Path start:          {format_config(path[0])}")
        print(f"Path end:            {format_config(path[-1])}")
    print(f"Path cost:           {res['cost']:.4f}")
    print(f"Explored (free):     {len(res['explored_free'])} nodes")
    print(f"Explored (collision):{len(res['explored_collision'])} nodes")
    print(f"A* expansions:       {res['expansions']}")
    print(f"Runtime:             {res['runtime']:.3f} seconds")

    if path:
        print(f"\nFirst 5 waypoints:")
        for i, node in enumerate(path[:5]):
            print(f"  [{i}] {format_config(node)}")
        if len(path) > 5:
            print(f"  ... ({len(path) - 5} more nodes)")
    # show noisy path (first 5)
    noisy = res.get('noisy_path', [])
    if noisy:
        print(f"\nFirst 5 noisy measurements:")
        for i, node in enumerate(noisy[:5]):
            print(f"  [{i}] ({node[0]:.3f}, {node[1]:.3f}, {node[2]:.3f})")
        if len(noisy) > 5:
            print(f"  ... ({len(noisy) - 5} more noisy nodes)")

    # Plot path and noisy path (Example 1)
    plotPaths(path, noisy, title="Doorway - Path vs Noisy Measurements", fileName="doorway_path_plot",
              start_config=res['start_config'], goal_config=res['goal_config'])

    # Example 2: Square obstacle environment
    print("\n" + "=" * 70)
    print("[Example 2] Running A* on PR2 square obstacle environment")
    print("-" * 70)

    res2 = plan_with_astar(
        env_file='pr2_square_obstacle.json',
        robot_key='pr2',
        goal_config=(1.3, 1.3, 0.0),  # Opposite corner from start
        dx=0.1,
        dy=0.1,
        dtheta=0.7854,  # pi/4
        variant='8',
        max_iter=100000,
        heuristic_scale=2.0,
        goal_tolerance=0.5,
        use_gui=False,  # Set to True if you want GUI
        add_theta_noise=True, #set to False to remove theta noise
    )

    path2 = res2['path']
    print(f"Start config:        {format_config(res2['start_config'])}")
    print(f"Goal config:         {format_config(res2['goal_config'])}")
    print(f"Path found:          {len(path2) > 0}")
    print(f"Path length:         {len(path2)} nodes")
    if path2:
        print(f"Path start:          {format_config(path2[0])}")
        print(f"Path end:            {format_config(path2[-1])}")
    print(f"Path cost:           {res2['cost']:.4f}")
    print(f"Explored (free):     {len(res2['explored_free'])} nodes")
    print(f"Explored (collision):{len(res2['explored_collision'])} nodes")
    print(f"A* expansions:       {res2['expansions']}")
    print(f"Runtime:             {res2['runtime']:.3f} seconds")

    if path2:
        print(f"\nFirst 5 waypoints:")
        for i, node in enumerate(path2[:5]):
            print(f"  [{i}] {format_config(node)}")
        if len(path2) > 5:
            print(f"  ... ({len(path2) - 5} more nodes)")
    # show noisy path (first 5)
    noisy2 = res2.get('noisy_path', [])
    if noisy2:
        print(f"\nFirst 5 noisy measurements:")
        for i, node in enumerate(noisy2[:5]):
            print(f"  [{i}] ({node[0]:.3f}, {node[1]:.3f}, {node[2]:.3f})")
        if len(noisy2) > 5:
            print(f"  ... ({len(noisy2) - 5} more noisy nodes)")

    # Plot path and noisy path (Example 2)
    plotPaths(path2, noisy2, title="Square Obstacle - Path vs Noisy Measurements", fileName="square_obstacle_path_plot",
              start_config=res2['start_config'], goal_config=res2['goal_config'])

    # Example 3: T-hallway environment
    print("\n" + "=" * 70)
    print("[Example 3] Running A* on PR2 T-hallway environment")
    print("-" * 70)

    res3 = plan_with_astar(
        env_file='pr2_t_hallway.json',
        robot_key='pr2',
        goal_config=(-3.0, 2.0, 0.0),  # Top-left of T
        dx=0.1,
        dy=0.1,
        dtheta=0.7854,  # pi/4
        variant='8',
        max_iter=100000,
        heuristic_scale=2.0,
        goal_tolerance=0.5,
        use_gui=False,  # Set to True if you want GUI
        add_theta_noise=True, #set to False to remove theta noise
    )

    path3 = res3['path']
    print(f"Start config:        {format_config(res3['start_config'])}")
    print(f"Goal config:         {format_config(res3['goal_config'])}")
    print(f"Path found:          {len(path3) > 0}")
    print(f"Path length:         {len(path3)} nodes")
    if path3:
        print(f"Path start:          {format_config(path3[0])}")
        print(f"Path end:            {format_config(path3[-1])}")
    print(f"Path cost:           {res3['cost']:.4f}")
    print(f"Explored (free):     {len(res3['explored_free'])} nodes")
    print(f"Explored (collision):{len(res3['explored_collision'])} nodes")
    print(f"A* expansions:       {res3['expansions']}")
    print(f"Runtime:             {res3['runtime']:.3f} seconds")

    if path3:
        print(f"\nFirst 5 waypoints:")
        for i, node in enumerate(path3[:5]):
            print(f"  [{i}] {format_config(node)}")
        if len(path3) > 5:
            print(f"  ... ({len(path3) - 5} more nodes)")
    # show noisy path (first 5)
    noisy3 = res3.get('noisy_path', [])
    if noisy3:
        print(f"\nFirst 5 noisy measurements:")
        for i, node in enumerate(noisy3[:5]):
            print(f"  [{i}] ({node[0]:.3f}, {node[1]:.3f}, {node[2]:.3f})")
        if len(noisy3) > 5:
            print(f"  ... ({len(noisy3) - 5} more noisy nodes)")

    # Plot path and noisy path (Example 3)
    plotPaths(path3, noisy3, title="T-Hallway - Path vs Noisy Measurements", fileName="t_hallway_path_plot",
              start_config=res3['start_config'], goal_config=res3['goal_config'])

    print("\n" + "=" * 70)
    print("Runner complete.")
    print("=" * 70)


if __name__ == '__main__':
    main()
