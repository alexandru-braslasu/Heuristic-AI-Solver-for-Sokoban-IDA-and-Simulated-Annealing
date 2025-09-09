from search_methods.solver import Solver
from sokoban import moves
from search_methods.heuristics import closest_box_to_player, farthest_box_to_player, closest_target, farthest_target, hungarian_match, can_be_moved, in_border, can_move_here, order_actions

MOVE = {(0, 1): moves.RIGHT, (0, -1): moves.LEFT, (-1, 0): moves.DOWN, (1, 0): moves.UP}
INSUCCES = (1 << 31) - 1

class IDAStar(Solver):
    def __init__(self, map, heuristic, type, target=None):
        super().__init__(map)
        self.h = heuristic
        self.type = type
        self.movements_player = []
        self.completed = {}
        self.targeted = []
        self.number_states = 0
        self.undo_moves = 0
        self.target = target

    def solve(self):
        if self.type == "move_boxes":
            self.sf = self.map.targets
        else:
            self.sf = [self.target]
        self.box_target_match = hungarian_match(self.map.boxes, self.sf, self.h)
        self.ordered = order_actions(self.map, self.box_target_match, self.sf)
        for i in range(len(self.sf)):
            if self.type == "move_boxes":
                box_name = self.ordered[i]
                #box_name = closest_box_to_player(self.map, self.map.player, self.map.boxes, self.targeted, self.sf, self.h)
                #box_name = farthest_box_to_player(self.map, self.map.player, self.map.boxes, self.targeted, self.sf, self.h)
                if box_name == "":
                    return INSUCCES
                self.st = (self.map.boxes[box_name].x, self.map.boxes[box_name].y)
                target = self.box_target_match[box_name]
                #target = closest_target(self.st, self.sf, self.h, self.completed)
                #target = farthest_target(self.st, self.sf, self.h, self.completed)
            else:
                self.st = (self.map.player.x, self.map.player.y)
                target = self.target
            self.p = {}
            limita = self.h(self.st, target)
            self.p[self.st] = None
            while (True):
                new_map = self.map.copy()
                if self.type == "move_boxes":
                    r = self.dfs_boxes(new_map, i, 0, limita, [])
                    self.undo_moves += new_map.undo_moves
                else:
                    r = self.dfs_player(new_map, 0, limita)
                    self.undo_moves += new_map.undo_moves
                if self.is_solution(r) == True:
                    break
                if r == INSUCCES:
                    break
                limita = r
        return r

    def dfs_boxes(self, map, idx, g, limita, sol, dir=None):
        dx = [-1, 0, 1, 0]
        dy = [0, 1, 0, -1]
        self.undo_moves += map.undo_moves
        self.number_states += 1
        box_name = self.ordered[idx]
        #box_name = closest_box_to_player(map, map.player, map.boxes, self.targeted, self.sf, self.h)
        #box_name = farthest_box_to_player(map, map.player, map.boxes, self.targeted, self.sf, self.h)
        if box_name == "":
            return INSUCCES
        loc = (map.boxes[box_name].x, map.boxes[box_name].y)
        target = self.box_target_match[box_name]
        #target = closest_target(loc, self.sf, self.h, self.completed)
        #target = farthest_target(loc, self.sf, self.h, self.completed)
        if isinstance(limita, int) and g + self.h(loc, target) > limita:
            self.undo_moves += map.undo_moves
            return g + self.h(loc, target)
        if loc == target:
            self.targeted.append(loc)
            if len(self.movements_player) != 0:
                movements = sol + [(loc[0] - dx[dir], loc[1] - dy[dir])]
                self.movements_player += movements[1:]
            else:
                movements = sol + [(loc[0] - dx[dir], loc[1] - dy[dir])]
                self.movements_player += movements
            self.undo_moves += map.undo_moves
            self.map = map
            return self.path(loc)
        min = INSUCCES
        for i in range(4):
            new_loc = (loc[0] + dx[i], loc[1] + dy[i])
            new_map = map.copy()
            new_map.map[loc[0]][loc[1]] = 0
            if in_border(new_map, new_loc[0], new_loc[1]) == False or map.map[new_loc[0]][new_loc[1]] not in [0, 3] or can_be_moved(new_map, new_loc[0], new_loc[1], self.sf) == False:
                continue
            opp_dir = (-dx[i], -dy[i])
            opp_loc = (loc[0] + opp_dir[0], loc[1] + opp_dir[1])
            if in_border(new_map, opp_loc[0], opp_loc[1]) == False or map.map[opp_loc[0]][opp_loc[1]] not in [0, 3] or can_move_here(map, opp_loc) == False:
                continue
            ida_star_player = IDAStar(map.copy(), self.h, "move_player", opp_loc)
            r = ida_star_player.solve()
            self.number_states += ida_star_player.number_states
            if r != INSUCCES:
                if new_loc not in self.path(loc):
                    self.p[new_loc] = loc
                    new_map = map.copy()
                    r.reverse()
                    prec = r[0]
                    for poz in r[1:]:
                        new_map.apply_move(MOVE[(poz[0] - prec[0], poz[1] - prec[1])])
                        prec = poz
                    new_map.apply_move(MOVE[(dx[i], dy[i])])
                    if dx[i] != 0:
                        d = dx[i]
                    else:
                        d = dy[i]
                    r = self.dfs_boxes(new_map, idx, g + 1, limita, sol + r, i)
                    if self.is_solution(r) == True:
                        return r
                    if r != INSUCCES and min == INSUCCES or isinstance(r, int) == True and isinstance(min, int) == True and r < min:
                        min = r
        return min

    def dfs_player(self, map, g, limita):
        self.undo_moves += map.undo_moves
        self.number_states += 1
        loc = (map.player.x, map.player.y)
        target = closest_target(loc, self.sf, self.h, self.completed)
        if g + self.h(loc, target) > limita:
            self.undo_moves += map.undo_moves
            return g + self.h(loc, target)
        if loc == target:
            self.undo_moves += map.undo_moves
            return self.path(loc)
        min = INSUCCES
        for sj in map.get_neighbours():
            if self.no_modification(sj) == True:
                new_loc = (sj.player.x, sj.player.y)
                if new_loc not in self.path(loc):
                    self.p[new_loc] = loc
                    r = self.dfs_player(sj, g + 1, limita)
                    if self.is_solution(r) == True:
                        return r
                    if r != INSUCCES and min == INSUCCES or r < min:
                        min = r
        return min

    def no_modification(self, sj):
        harta1 = self.map.map
        harta2 = sj.map
        for i in range(self.map.length):
            for j in range(self.map.width):
                if harta1[i][j] == 2 and harta2[i][j] != 2:
                    return False
        return True

    def is_solution(self, r):
        if isinstance(r, list) == False:
            return False
        if r[0] in self.sf and r[len(r) - 1] == self.st:
            self.completed[r[0]] = True
            return True
        return False

    def path(self, s):
        res = []
        while s != None:
            res.append(s)
            if s in self.p:
                s = self.p[s]
            else:
                s = None
        return res
