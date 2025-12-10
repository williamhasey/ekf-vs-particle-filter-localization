#!/usr/bin/env python3
"""
run_planner.py: Example runner that calls plan_with_astar from getPath.py
and outputs detailed results.
"""

import sys
from getPath import plan_with_astar, compute_path_cost


def format_config(config):
    """Format a config tuple as a readable string."""
    return f"({config[0]:.3f}, {config[1]:.3f}, {config[2]:.3f})"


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

    # Example 2: Table environment (if file exists)
    print("\n" + "=" * 70)
    print("[Example 2] Running A* on PR2 table environment")
    print("-" * 70)

    try:
        res2 = plan_with_astar(
            env_file='pr2table.json',
            robot_key='pr2',
            goal_config=(2.0, 0.0, 0.0),
            dx=0.1,
            dy=0.1,
            dtheta=0.7854,
            variant='8',
            max_iter=100000,
            heuristic_scale=2.0,
            goal_tolerance=0.5,
            use_gui=False,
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
        noisy2 = res2.get('noisy_path', [])
        if noisy2:
            print(f"\nFirst 5 noisy measurements:")
            for i, node in enumerate(noisy2[:5]):
                print(f"  [{i}] ({node[0]:.3f}, {node[1]:.3f}, {node[2]:.3f})")
            if len(noisy2) > 5:
                print(f"  ... ({len(noisy2) - 5} more noisy nodes)")
    except Exception as e:
        print(f"[Info] Could not run on pr2table.json: {e}")

    print("\n" + "=" * 70)
    print("Runner complete.")
    print("=" * 70)


if __name__ == '__main__':
    main()
