import random as rd
import numpy as np
import math
from sokoban import moves
from search_methods.solver import Solver
from search_methods.heuristics import hungarian_match, order_actions, in_border, can_be_moved_simulated, can_move_here, minimal_distance

MOVE = {(0, 1): moves.RIGHT, (0, -1): moves.LEFT, (-1, 0): moves.DOWN, (1, 0): moves.UP}
dx = [-1, 0, 1, 0]
dy = [0, -1, 0, 1]

class SimulatedAnnealing(Solver):
    def __init__(self, map, Tinit, Tfinal, cooling, type, heuristic, second_heuristic, target=None):
        super().__init__(map)
        self.map = map
        self.Tinit = Tinit
        self.Tfinal = Tfinal
        self.cooling = cooling
        self.h = heuristic
        self.h1 = second_heuristic
        self.type = type
        self.targeted = []
        self.movements_player = []
        self.found_solution = False
        self.number_states = 0
        self.shuffled = 0
        self.undo_moves = 0
        if type == "move_player":
            self.sf = [target]
        else:
            self.sf = map.targets

    def solve(self):
        map = self.map.copy()
        T = self.Tinit
        self.box_target_match = hungarian_match(self.map.boxes, self.sf, self.h)
        self.ordered = order_actions(self.map, self.box_target_match, self.sf)
        new_map = map
        idx = 0
        while T > self.Tfinal:
            if self.type == "move_player":
                if self.found_solution == False:
                    loc = (new_map.player.x, new_map.player.y)
                    self.movements_player.append(loc)
                    if loc == (self.sf[0]):
                        self.found_solution = True
                new_map = self.alege_succesor_player(map, self.h)
            else:
                if T < (self.Tinit - self.Tfinal) / 3 and self.shuffled == 0:
                    self.change_targets(new_map, self.ordered[idx])
                    self.shuffled = 1
                if self.found_solution == False:
                    loc = (new_map.boxes[self.ordered[idx]].x, new_map.boxes[self.ordered[idx]].y)
                    if loc == self.box_target_match[self.ordered[idx]]:
                        if idx == len(self.sf) - 1:
                            self.movements_player.append((new_map.player.x, new_map.player.y))
                            self.found_solution = True
                            break
                        else:
                            idx += 1
                new_map = self.alege_succesor_boxes(map, idx, self.h)
                if new_map == None:
                    self.ordered[idx:] = self.ordered[idx:][::-1]
                    new_map = self.alege_succesor_boxes(map, idx, self.h)
                    if new_map == None:
                        break
            self.undo_moves += new_map.undo_moves
            if self.eval(new_map, self.box_target_match, self.h) < self.eval(map, self.box_target_match, self.h):
                map = new_map
            else:
                if rd.random() <= math.exp(-(self.eval(new_map, self.box_target_match, self.h) - self.eval(map, self.box_target_match, self.h)) / T):
                    map = new_map
            T = self.cooling * T

    def eval(self, map, box_target_match, heuristic):
        if self.type == "move_boxes":
            sum_dists = 0
            for i in range(1, len(map.boxes) + 1):
                box = map.boxes[f"box{i}"]
                sum_dists += heuristic((box.x, box.y), box_target_match[f"box{i}"])
            return sum_dists
        return heuristic((map.player.x, map.player.y), self.sf[0])

    def alege_succesor_player(self, map, h):
        self.number_states += 1
        loc = (map.player.x, map.player.y)
        best_succ = None
        bes_cost = (1 << 31) - 1
        best_cost1 = (1 << 31) - 1
        for i in range(4):
            new_loc = (loc[0] + dx[i], loc[1] + dy[i])
            if in_border(map, new_loc[0], new_loc[1]) == False or map.map[new_loc[0]][new_loc[1]] not in [0, 3] or new_loc in self.movements_player:
                continue
            if h(new_loc, self.sf[0]) < bes_cost:
                bes_cost = h(new_loc, self.sf[0])
                best_cost1 = self.h1(new_loc, self.sf[0])
                best_succ = new_loc
            elif h(new_loc, self.sf[0]) == bes_cost:
                if self.h1(new_loc, self.sf[0]) < best_cost1:
                    best_cost1 = self.h1(new_loc, self.sf[0])
                    best_succ = new_loc
        self.undo_moves += map.undo_moves
        new_map = map.copy()
        if best_succ == None:
            return new_map
        new_map.apply_move(MOVE[(best_succ[0] - loc[0], best_succ[1] - loc[1])])
        self.undo_moves += new_map.undo_moves
        return new_map

    def alege_succesor_boxes(self, map, idx, h):
        self.number_states += 1
        box = map.boxes[self.ordered[idx]]
        box_loc = (box.x, box.y)
        choice = None
        min_dist = (1 << 31) - 1
        min_dist_eq = (1 << 31) - 1
        for i in range(4):
            new_loc = (box_loc[0] + dx[i], box_loc[1] + dy[i])
            opp_loc = (box_loc[0] - dx[i], box_loc[1] - dy[i])
            aux_map = map.copy()
            if in_border(aux_map, opp_loc[0], opp_loc[1]) == False or in_border(aux_map, new_loc[0], new_loc[1]) == False:
                continue
            if aux_map.map[new_loc[0]][new_loc[1]] not in [0, 3] or can_be_moved_simulated(aux_map, new_loc[0], new_loc[1], box_loc, self.sf) == False:
                continue
            if aux_map.map[opp_loc[0]][opp_loc[1]] not in [0, 3] or can_move_here(aux_map, opp_loc) == False:
                continue
            precis_cost = minimal_distance(map, new_loc, self.box_target_match[self.ordered[idx]]) - h(new_loc, self.box_target_match[self.ordered[idx]])
            if precis_cost < min_dist:
                min_dist = precis_cost
                choice = opp_loc
            elif precis_cost == min_dist and h(new_loc, self.box_target_match[self.ordered[idx]]) <= min_dist_eq:
                    min_dist_eq = h(new_loc, self.box_target_match[self.ordered[idx]])
                    choice = opp_loc
            self.undo_moves += aux_map.undo_moves
        if choice == None:
            return None
        sa = SimulatedAnnealing(map, self.Tinit, self.Tfinal, self.cooling, "move_player", self.h, self.h1, choice)
        sa.solve()
        self.undo_moves += map.undo_moves
        self.number_states += sa.number_states
        new_map = map.copy()
        for next_loc in sa.movements_player[1:]:
            if (next_loc[0] - new_map.player.x, next_loc[1] - new_map.player.y) in MOVE:
                new_map.apply_move(MOVE[(next_loc[0] - new_map.player.x, next_loc[1] - new_map.player.y)])
            else:
                tg = self.box_target_match[self.ordered[idx]]
                self.box_target_match[self.ordered[idx]] = self.box_target_match[self.ordered[idx + 1]]
                self.box_target_match[self.ordered[idx + 1]] = tg
                return new_map
        if len(self.movements_player) == 0:
            self.movements_player += sa.movements_player
        elif len(self.movements_player) > 0 and self.movements_player[-1] != sa.movements_player[0]:
            self.movements_player += sa.movements_player
        new_map.apply_move(MOVE[(box_loc[0] - choice[0], box_loc[1] - choice[1])])
        return new_map

    def change_targets(self, map, box_name):
        for box, target in self.box_target_match.items():
            if map.boxes[box_name].x == target[0] and box != box_name:
                save_target = self.box_target_match[box_name]
                self.box_target_match[box_name] = self.box_target_match[box]
                self.box_target_match[box] = save_target
                return
        for box, target in self.box_target_match.items():
            if map.boxes[box_name].y == target[1] and box != box_name:
                save_target = self.box_target_match[box_name]
                self.box_target_match[box_name] = self.box_target_match[box]
                self.box_target_match[box] = save_target
                return
