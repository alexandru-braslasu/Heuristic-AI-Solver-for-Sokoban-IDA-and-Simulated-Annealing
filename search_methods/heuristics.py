from math import sqrt
import numpy as np
from scipy.optimize import linear_sum_assignment

dx = [-1, 0, 1, 0]
dy = [0, 1, 0, -1]

def manhattan_distance(a, b):
    xa, ya = a
    xb, yb = b
    return abs(xa - xb) + abs(ya - yb)

def euclidian_distance(a, b):
    xa, ya = a
    xb, yb = b
    return sqrt((xa - xb) ** 2 + (ya - yb) ** 2)

def closest_box_to_player(map, player, boxes, targeted, targets, heuristic):
    min_dist = (1 << 31) - 1
    box_name = ""
    for i in range(1, len(boxes) + 1):
        box = boxes[f"box{i}"]
        if (box.x, box.y) not in targeted and can_be_moved(map, box.x, box.y, targets):
            mnh_dist = heuristic((player.x, player.y), (box.x, box.y))
            if mnh_dist < min_dist:
                min_dist = mnh_dist
                box_name = f"box{i}"
    return box_name

def farthest_box_to_player(map, player, boxes, targeted, targets, heuristic):
    max_dist = 0
    box_name = ""
    for i in range(1, len(boxes) + 1):
        box = boxes[f"box{i}"]
        if (box.x, box.y) not in targeted and can_be_moved(map, box.x, box.y, targets):
            mnh_dist = heuristic((player.x, player.y), (box.x, box.y))
            if mnh_dist >= max_dist:
                max_dist = mnh_dist
                box_name = f"box{i}"
    return box_name

def hungarian_match(boxes, targets, heuristic):
    cost_matrix = []
    for i in range(1, len(boxes) + 1):
        box = boxes[f"box{i}"]
        lin = []
        for target in targets:
            lin.append(heuristic((box.x, box.y), target))
        cost_matrix.append(lin)
    cost_matrix = np.array(cost_matrix)
    idx_lin, idx_col = linear_sum_assignment(cost_matrix)
    box_target_match = {}
    for idx_box, idx_target in zip(idx_lin, idx_col):
        box_target_match[f"box{idx_box + 1}"] = targets[idx_target]
    return box_target_match

def can_be_moved(map, bx, by, targets):
    m = map.map
    if by - 1 >= 0 and by + 1 < map.width and m[bx][by - 1] in [0, 3] and m[bx][by + 1] in [0, 3]:
        return True
    if by - 1 >= 0 and by + 1 < map.width and (m[bx][by - 1] == 3 or m[bx][by + 1] == 3):
        return True
    if bx - 1 >= 0 and bx + 1 < map.length and m[bx - 1][by] in [0, 3] and m[bx + 1][by] in [0, 3]:
        return True
    if bx - 1 >= 0 and bx + 1 < map.length and (m[bx - 1][by] == 3 or m[bx + 1][by] == 3):
        return True
    if (bx, by) in targets:
        return True
    return False

def closest_target(player, targets, heuristic, completed):
    min_dist = (1 << 31) - 1
    loc = player
    for target in targets:
        if target not in completed:
            mnh_dist = heuristic(player, target)
            if mnh_dist <= min_dist:
                min_dist = mnh_dist
                loc = target
    return loc

def farthest_target(player, targets, heuristic, completed):
    max_dist = 0
    loc = player
    for target in targets:
        if target not in completed:
            mnh_dist = heuristic(player, target)
            if mnh_dist >= max_dist:
                max_dist = mnh_dist
                loc = target
    return loc

def in_border(map, x, y):
    if x >= 0 and x < map.length and y >= 0 and y < map.width:
        return True
    return False

def can_move_here(map, finish):
    harta = map.copy().map
    q = set()
    q.add((map.player.x, map.player.y))
    harta[map.player.x][map.player.y] = 5
    while len(q) != 0:
        x, y = q.pop()
        if (x, y) == finish:
            return True
        for i in range(4):
            x1 = x + dx[i]
            y1 = y + dy[i]
            if in_border(map, x1, y1) and harta[x1][y1] != 1 and harta[x1][y1] != 2 and harta[x1][y1] != 5:
                harta[x1][y1] = 5
                q.add((x1, y1))
    return False

def minimal_distance(map, start, finish):
    harta = map.copy().map
    distances = [[((1 << 31) - 1) for _ in range(map.width)] for _ in range(map.length)]
    q = set()
    q.add(start)
    harta[start[0]][start[1]] = 5
    distances[start[0]][start[1]] = 0
    while len(q) != 0:
        x, y = q.pop()
        if (x, y) == finish:
            return distances[x][y]
        for i in range(4):
            x1 = x + dx[i]
            y1 = y + dy[i]
            if in_border(map, x1, y1) and harta[x1][y1] != 1 and harta[x1][y1] != 2 and harta[x1][y1] != 5:
                harta[x1][y1] = 5
                if distances[x][y] + 1 < distances[x1][y1]:
                    distances[x1][y1] = distances[x][y] + 1
                    q.add((x1, y1))
    return ((1 << 31) - 1)

def blocked_by_others(map, start, finish, targets):
    blocking = []
    harta = map.map
    q = set()
    q.add(start)
    harta[start[0]][start[1]] = 4
    while len(q) != 0:
        pos = q.pop()
        if pos == finish:
            return []
        harta[pos[0]][pos[1]] = 2
        for i in range(4):
            next_pos = (pos[0] + dx[i], pos[1] + dy[i])
            opp_pos = (pos[0] - dx[i], pos[1] - dy[i])
            if in_border(map, next_pos[0], next_pos[1]) == True and in_border(map, opp_pos[0], opp_pos[1]) == True and can_move_here(map, opp_pos) == True:
                if harta[opp_pos[0]][opp_pos[1]] in [0, 3, 4] and harta[next_pos[0]][next_pos[1]] in [0, 3]:
                    harta[next_pos[0]][next_pos[1]] = 4
                    q.add(next_pos)
            if in_border(map, next_pos[0], next_pos[1]) == True and in_border(map, opp_pos[0], opp_pos[1]) == True and harta[opp_pos[0]][opp_pos[1]] == 2 and harta[next_pos[0]][next_pos[1]] in [0, 3] and opp_pos in targets:
                blocking.append(opp_pos)
        harta[pos[0]][pos[1]] = 4
    return blocking

def match_pos_to_name(box_target_match, pos):
    for box_name, target in box_target_match.items():
        if pos == target:
            return box_name

def order_actions(map, box_target_match, targets):
    ordered = list(box_target_match.keys())
    loc = {}
    for i, e in enumerate(ordered):
        loc[e] = i
    graph = {}
    for e in ordered:
        graph[e] = []
    base_map = map.copy()
    for box_name in ordered:
        new_map = base_map.copy()
        box = new_map.boxes[box_name]
        blocking = blocked_by_others(new_map, (box.x, box.y), box_target_match[box_name], targets)
        for pos in blocking:
            graph[box_name].append(match_pos_to_name(box_target_match, pos))
        base_map.map[box.x][box.y] = 0
        base_map.map[box_target_match[box_name][0]][box_target_match[box_name][1]] = 2
    for b in ordered:
        for b1 in graph[b]:
            aux = loc[b1]
            loc[b1] = loc[b]
            loc[b] = aux
    for k, i in loc.items():
        ordered[i] = k
    return ordered

def can_be_moved_simulated(map, bx, by, box_loc, targets):
    m = map.map
    if by - 1 >= 0 and by + 1 < map.width and (m[bx][by - 1] in [0, 3] or box_loc[1] == by - 1) and (m[bx][by + 1] in [0, 3] or box_loc[1] == by + 1):
        return True
    if by - 1 >= 0 and by + 1 < map.width and (m[bx][by - 1] == 3 or m[bx][by + 1] == 3):
        return True
    if bx - 1 >= 0 and bx + 1 < map.length and (m[bx - 1][by] in [0, 3] or box_loc[0] == bx - 1) and (m[bx + 1][by] in [0, 3] or box_loc[0] == bx + 1):
        return True
    if bx - 1 >= 0 and bx + 1 < map.length and (m[bx - 1][by] == 3 or m[bx + 1][by] == 3):
        return True
    if (bx, by) in targets:
        return True
    return False
