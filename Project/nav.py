import heapq
import cv2
import numpy as np

RES = 10
ROBOT_RADIUS = 80
MARGIN = 20
WEIGHT = 5.0
DROP_RATE = 100.0
NEIGHBOURS = [(1, 0), (-1, 0), (0, 1), (0, -1), (1, 1), (1, -1), (-1, 1), (-1, -1)]


def create_costmap(obstacle_map, res=RES, r_robot=ROBOT_RADIUS, margin=MARGIN, w=WEIGHT, drop_rate=DROP_RATE):
    free = np.pad(obstacle_map, 1, constant_values=1) == 0
    dists = cv2.distanceTransform(free.astype(np.uint8), cv2.DIST_L2, cv2.DIST_MASK_PRECISE)[1:-1, 1:-1] * res
    dists = np.maximum(dists - np.sqrt(2) * res, 0)
    safe_dist = r_robot + margin
    costs = 1.0 + w * np.exp(-np.maximum(dists - safe_dist, 0) / drop_rate)
    costs[dists <= safe_dist] = np.inf
    return costs


def astar(costs, start, goal, res):
    rows, cols = costs.shape
    for x, y in (start, goal):
        if not (0 <= x < rows and 0 <= y < cols):
            raise ValueError("goal outside of map")
        if not np.isfinite(costs[x, y]):
            raise ValueError("cannot go to obstacle")

    def h(cell):
        return res * np.hypot(cell[0] - goal[0], cell[1] - goal[1])

    start, goal = tuple(start), tuple(goal)
    g = np.full((rows, cols), np.inf)
    g[start] = 0.0
    parent = {}
    frontier = [(h(start), 0.0, start)]
    while frontier:
        _, g_prev, curr = heapq.heappop(frontier)
        if g_prev > g[curr]:
            continue
        if curr == goal:
            path = [curr]
            while curr != start:
                curr = parent[curr]
                path.append(curr)
            return path[::-1]
        x, y = curr
        for dx, dy in NEIGHBOURS:
            nx, ny = x + dx, y + dy
            if not (0 <= nx < rows and 0 <= ny < cols) or not np.isfinite(costs[nx, ny]):
                continue
            if dx and dy and not (np.isfinite(costs[x, ny]) and np.isfinite(costs[nx, y])):
                continue
            new_g = g[curr] + (costs[nx, ny] + costs[curr]) / 2 * res * np.hypot(dx, dy)
            if new_g < g[nx, ny]:
                g[nx, ny] = new_g
                parent[(nx, ny)] = curr
                heapq.heappush(frontier, (new_g + h((nx, ny)), new_g, (nx, ny)))
    return None


def pos_to_cell(pos, res):
    x, y = pos
    return int(np.floor(y / res)), int(np.floor(x / res))


def path_cell_to_pos(path, res):
    return None if path is None else [((col + 0.5) * res, (row + 0.5) * res) for row, col in path]


def nearest_free(costs, cell):
    free = np.argwhere(np.isfinite(costs))
    return tuple(free[np.argmin(np.hypot(*(free - cell).T))]) if len(free) else cell


def global_navigation(obstacle_map, robot_pos, goal_pos):
    costs = create_costmap(obstacle_map)
    start = nearest_free(costs, pos_to_cell(robot_pos, RES))
    goal = nearest_free(costs, pos_to_cell(goal_pos, RES))
    path = path_cell_to_pos(astar(costs, start, goal, RES), RES)
    return None if path is None else [tuple(robot_pos)] + path
