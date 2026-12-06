import heapq
import math
import cv2
import numpy as np

RES = 10
ROBOT_RADIUS = 80
MARGIN = 20
WEIGHT = 5.0
BORDER_WEIGHT = 2.0
DROP_RATE = 100.0
NEIGHBOURS = [(1, 0), (-1, 0), (0, 1), (0, -1), (1, 1), (1, -1), (-1, 1), (-1, -1)]


def edge_distance(free, res):
    return cv2.distanceTransform(free.astype(np.uint8), cv2.DIST_L2, cv2.DIST_MASK_PRECISE) * res - res / 2


def create_costmap(obstacle_map, res=RES):
    safe = ROBOT_RADIUS + MARGIN
    to_obstacle = edge_distance(obstacle_map == 0, res)
    to_border = edge_distance(np.pad(np.ones(obstacle_map.shape), 1), res)[1:-1, 1:-1]
    costs = 1 + WEIGHT * np.exp(-(to_obstacle - safe) / DROP_RATE) + BORDER_WEIGHT * np.exp(-to_border / DROP_RATE)
    costs[to_obstacle < safe] = np.inf
    return costs


def astar(costs, start, goal, res):
    rows, cols = costs.shape
    for x, y in (start, goal):
        if not (0 <= x < rows and 0 <= y < cols):
            raise ValueError("goal outside of map")
        if not np.isfinite(costs[x, y]):
            raise ValueError("cannot go to obstacle")

    def h(cell):
        return res * math.hypot(cell[0] - goal[0], cell[1] - goal[1])

    cost, free = costs.tolist(), np.isfinite(costs).tolist()
    start, goal = tuple(start), tuple(goal)
    g = {start: 0.0}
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
            if not (0 <= nx < rows and 0 <= ny < cols) or not free[nx][ny]:
                continue
            if dx and dy and not (free[x][ny] and free[nx][y]):
                continue
            new_g = g[curr] + (cost[nx][ny] + cost[x][y]) / 2 * res * math.hypot(dx, dy)
            if new_g < g.get((nx, ny), math.inf):
                g[(nx, ny)] = new_g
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
    if if len(free):
        return tuple(free[np.argmin(np.hypot(*(free - cell).T))]
    else:
        return cell


def global_navigation(obstacle_map, robot_pos, goal_pos):
    costs = create_costmap(obstacle_map)
    start = nearest_free(costs, pos_to_cell(robot_pos, RES))
    goal = nearest_free(costs, pos_to_cell(goal_pos, RES))
    path = path_cell_to_pos(astar(costs, start, goal, RES), RES)
    return None if path is None else [tuple(robot_pos)] + path
