# ...existing code...
import numpy as np
from utils import get_collision_fn_PR2, load_env, execute_trajectory, draw_sphere_marker
from pybullet_tools.utils import connect, disconnect, get_joint_positions, wait_if_gui, set_joint_positions, joint_from_name, get_link_pose, link_from_name
from pybullet_tools.pr2_utils import PR2_GROUPS
import time
### YOUR IMPORTS HERE ###
import math
import matplotlib.pyplot as plt
from queue import PriorityQueue

#########################

#sensor start

ROBOT_ID = None
BASE_JOINTS = None

# measurement noise std devs
POS_STD = 0.12
YAW_STD = 0.12


trueX = []
trueY = []
measX = []
measY = []



#sensor end

# ------------------ new helper functions / A* refactor ------------------

def wrap_angle(theta):
    return ((theta + math.pi) % (2 * math.pi)) - math.pi

def angle_difference(a, b):
    # shortest absolute difference between two angles
    diff = abs(a - b)
    return min(diff, 2 * math.pi - diff)

def make_discrete(node, dx, dy, dtheta):
    x, y, theta = node
    x = round(x / dx) * dx
    y = round(y / dy) * dy
    theta = round(theta / dtheta) * dtheta
    theta = wrap_angle(theta)
    return (round(x, 3), round(y, 3), round(theta, 3))

def euclidean_with_angle(n, m):
    # distance metric accounting for wrap-around angle
    dx = n[0] - m[0]
    dy = n[1] - m[1]
    dtheta = angle_difference(n[2], m[2])
    return math.sqrt(dx*dx + dy*dy + dtheta*dtheta)

def build_primitives(dx, dy, dtheta, variant='8'):
    if variant == '8':
        posMoves = [(dx, 0.0), (-dx, 0.0), (0.0, dy), (0.0, -dy),
                    (dx, dy), (-dx, dy), (dx, -dy), (-dx, -dy)]
    else:
        posMoves = [(dx, 0.0), (-dx, 0.0), (0.0, dy), (0.0, -dy)]
    thetaMoves = [0.0, dtheta, -dtheta]
    return posMoves, thetaMoves

def reconstruct_path(parent_dict, goal_node):
    path = []
    node = goal_node
    while node is not None:
        path.append(node)
        node = parent_dict.get(node, None)
    path.reverse()
    return path

def astar_search(start, goal, collision_fn, dx=0.1, dy=0.1, dtheta=(math.pi/4),
                 variant='8', max_iter=100000, heuristic_scale=1.0, goal_tolerance=0.5):
    """
    Grid-based A* in SE(2). Returns (path_list, explored_free_list, explored_collision_list, expansions).
    start, goal are full float tuples; they will be discretized here.
    """
    posMoves, thetaMoves = build_primitives(dx, dy, dtheta, variant)

    start_d = make_discrete(start, dx, dy, dtheta)
    goal_d = make_discrete(goal, dx, dy, dtheta)

    frontier = PriorityQueue()
    frontier.put((0.0, start_d))

    parent = {start_d: None}
    g_cost = {start_d: 0.0}
    explored_free = []
    explored_collision = []

    iteration = 0
    collision_cache = {}

    def is_collision(node):
        if node not in collision_cache:
            collision_cache[node] = collision_fn(node)
        return collision_cache[node]

    def at_goal(node):
        if (abs(node[0] - goal_d[0]) < dx * goal_tolerance and
            abs(node[1] - goal_d[1]) < dy * goal_tolerance and
            angle_difference(node[2], goal_d[2]) < dtheta * goal_tolerance):
            return True
        return False

    while not frontier.empty():
        _, current = frontier.get()

        if current in explored_free:
            continue

        iteration += 1
        if iteration > max_iter:
            break

        if at_goal(current):
            return reconstruct_path(parent, current), explored_free, explored_collision, iteration

        if is_collision(current):
            explored_collision.append(current)
            continue
        else:
            explored_free.append(current)

        for pm in posMoves:
            for tm in thetaMoves:
                nx = current[0] + pm[0]
                ny = current[1] + pm[1]
                ntheta = wrap_angle(current[2] + tm)
                neighbor = make_discrete((nx, ny, ntheta), dx, dy, dtheta)

                if is_collision(neighbor):
                    explored_collision.append(neighbor)
                    continue

                tentative_g = g_cost[current] + euclidean_with_angle(current, neighbor)
                if (neighbor not in g_cost) or (tentative_g < g_cost[neighbor]):
                    g_cost[neighbor] = tentative_g
                    f = tentative_g + heuristic_scale * euclidean_with_angle(neighbor, goal_d)
                    frontier.put((f, neighbor))
                    parent[neighbor] = current

    # no path found
    return [], explored_free, explored_collision, iteration

# ------------------ end helpers ------------------


def compute_path_cost(path_list):
    """Compute total cost for a discrete SE(2) path using the euclidean_with_angle metric."""
    total = 0.0
    for i in range(len(path_list) - 1):
        total += euclidean_with_angle(path_list[i], path_list[i + 1])
    return total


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


def plan_with_astar(env_file='pr2doorway.json', robot_key='pr2', goal_config=(2.6, -1.3, -np.pi/2),
                    dx=0.1, dy=0.1, dtheta=math.pi/4, variant='8', max_iter=100000,
                    heuristic_scale=2.0, goal_tolerance=0.5, use_gui=True, start_config=None,
                    add_theta_noise=False, rng_seed=None, yaw_std=YAW_STD):
    """
    Load environment from `env_file`, initialize robot and sensor, and run A*.
    Returns: dict containing keys: path, explored_free, explored_collision, expansions, cost, runtime
    """
    # initialize PyBullet
    connect(use_gui=use_gui)

    # load robot and obstacle resources (uses `load_env` from project HW3files/utils)
    robots, obstacles = load_env(env_file)

    # define active DoFs for base
    base_joints = [joint_from_name(robots[robot_key], name) for name in PR2_GROUPS['base']]

    # collision function for this robot and obstacle set
    collision_fn = get_collision_fn_PR2(robots[robot_key], base_joints, list(obstacles.values()))

    # start and goal
    if start_config is None:
        start_config = tuple(get_joint_positions(robots[robot_key], base_joints))
    else:
        # allow user-supplied start config (iterable)
        start_config = tuple(start_config)

    start_time = time.time()

    path, explored_free, explored_collision, expansions = astar_search(
        start_config, goal_config, collision_fn,
        dx=dx, dy=dy, dtheta=dtheta, variant=variant,
        max_iter=max_iter, heuristic_scale=heuristic_scale,
        goal_tolerance=goal_tolerance
    )

    runtime = time.time() - start_time
    cost = compute_path_cost(path) if path else float('inf')

    # create noisy path measurements corresponding to each path node
    noisy_path = []
    if path:
        # rng_seed makes noisy runs repeatable when provided
        if rng_seed is None:
            rng = np.random.default_rng()
        else:
            rng = np.random.default_rng(rng_seed)

        # generate noisy measurements: by default only x/y are noisy; theta noise optional
        noisy_path = [noisy_measurement_from_pose(node, pos_std=POS_STD, yaw_std=(yaw_std if add_theta_noise else 0.0), rng=rng, add_theta_noise=add_theta_noise) for node in path]

    result = {
        'path': path,
        'noisy_path': noisy_path,
        'explored_free': explored_free,
        'explored_collision': explored_collision,
        'expansions': expansions,
        'cost': cost,
        'runtime': runtime,
        'start_config': start_config,
        'goal_config': goal_config,
    }

    return result


def get_path(env_file='pr2doorway.json', robot_key='pr2', goal_config=(2.6, -1.3, -np.pi/2), **kwargs):
    """Convenience wrapper: run planner and return only the path (or empty list).

    Additional planner parameters may be passed via kwargs (dx, dy, dtheta, etc.).
    """
    res = plan_with_astar(env_file=env_file, robot_key=robot_key, goal_config=goal_config, **kwargs)
    return res.get('path', [])


def main(screenshot=False):
    # Example usage: run planner on default doorway environment
    res = plan_with_astar(env_file='pr2doorway.json', robot_key='pr2')

    path = res['path']
    explored_free = res['explored_free']
    explored_collision = res['explored_collision']

    if path:
        print("Path found")
        print(path)
        print(len(path))
    else:
        print("No Path found after max iterations")

    print(f"Total explored free nodes: {len(explored_free)}")
    print(f"Total explored colliding nodes: {len(explored_collision)}")
    print(f"Run Time: {res['runtime']:.2f}s")
    print(f"Path cost: {res['cost']:.3f}")
    print(f"Total expansions: {res['expansions']}")

    # plot sensor log (if any)
    true_x = np.array(trueX)
    true_y = np.array(trueY)
    meas_x = np.array(measX)
    meas_y = np.array(measY)

    if true_x.size and meas_x.size:
        plt.figure()
        plt.plot(true_x, true_y, '-o', label='True path')
        plt.plot(meas_x, meas_y, 'x', label='Sensor measurements')
        plt.xlabel('x [m]')
        plt.ylabel('y [m]')
        plt.title('True vs noisy measured trajectory')
        plt.axis('equal')
        plt.legend()
        plt.show()


if __name__ == '__main__':
    main()
# ...existing code...