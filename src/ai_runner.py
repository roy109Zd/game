import pygame
import math
import heapq
import random
from collections import deque
from settings import *

class AIRunner:
    show_path = False  # 静态变量，用于运行时切换（快捷键 P）
    path_draw_level = 0  # 0=不显示,1=线,2=点（可在开始界面配置）

    def __init__(self, x, y, door_rects, difficulty="medium", vision="full", strategy="known",
             vision_shape="扇形", key_required=False, key_pos=None):
        # 基本位置/运动属性
        self.rect = pygame.Rect(x, y, PLAYER_SIZE, PLAYER_SIZE)
        self.vx = 0
        self.vy = 0
        self.color = (120, 200, 180)

        # 行为参数
        self.door_rects = door_rects or []
        self.door_pos = None
        self.discovered_door = False
        self.strategy = strategy
        # 若为已知策略，默认知道门的位置
        if self.strategy == "known":
            self.discovered_door = True
            if self.door_rects:
                try:
                    self.door_pos = self.door_rects[0].center
                except Exception:
                    self.door_pos = None
        self.vision_shape = vision_shape
        self.key_required = key_required
        self.key_pos = key_pos
        self.has_key = False

        # 难度/视觉配置
        self.diff_cfg = RUNNER_DIFFICULTY.get(difficulty, RUNNER_DIFFICULTY["medium"])
        base_speed = RUNNER_SPEED_BASE
        self.speed = base_speed * self.diff_cfg.get("speed_mult", 1.0)
        if vision == "full":
            self.vision_radius = RUNNER_VISION_FULL
        else:
            self.vision_radius = RUNNER_VISION_LIMITED * self.diff_cfg.get("vision_mult", 1.0)

        # 路径与寻路状态
        self.path = []
        self.path_index = 0
        self.replan_timer = self.diff_cfg.get("react_frames", 15)
        self._consecutive_zero_move = 0
        self.last_dx = 1
        self.last_dy = 0
        self.stuck_positions = []
        self._unstuck_cooldown = 0
        self._guard_rects_cache = []
        self.known_walls = []
        self.explore_target = None
        self.explore_timer = 0

        # 绘制缓存
        self.path_render_points = []  # 用于缓存路径点（绘制用）
        self._last_path_sig = None
        # 停滞惩罚系统
        self._stayed_frames = 0          # 在同一格停留的帧数
        self._last_cell = None           # 上一帧所在格

    def draw(self, screen):
        # ... 原有绘制身体和视野的代码 ...
        # 添加路径绘制：使用 path_draw_level 替代单一布尔
        level = AIRunner.path_draw_level if AIRunner.path_draw_level > 0 else (1 if AIRunner.show_path else 0)
        if level > 0 and self.path and len(self.path) > 0:
            points = []
            for cell in self.path:
                cx = cell[0] * GRID_CELL_SIZE + GRID_CELL_SIZE // 2
                cy = cell[1] * GRID_CELL_SIZE + GRID_CELL_SIZE // 2
                points.append((cx, cy))
            if level == 1 and len(points) > 1:
                # 加粗并描边以提高可见性
                pygame.draw.lines(screen, (40, 40, 40), False, points, 6)
                pygame.draw.lines(screen, (255, 200, 40), False, points, 3)
            # level 2: 绘制路径点（带描边）
            if level >= 2:
                for pt in points:
                    pygame.draw.circle(screen, (40, 40, 40), pt, 6)
                    pygame.draw.circle(screen, (255, 200, 40), pt, 4)

    # Guard 兼容接口
    def get_pos(self):
        return self.rect.center

    def _score_door(self, door_center, guard_rects, grid):
        """给一扇门打分——分数越低越安全（综合考虑距离、路径可达性、守卫威胁）"""
        dist = math.hypot(self.rect.centerx - door_center[0],
                          self.rect.centery - door_center[1])
        score = dist  # 基础分 = 直线距离

        if guard_rects and grid:
            path = self.a_star_to(self.rect.center, door_center, grid,
                                  guard_rects, block_guards=False)
            if not path:
                return score + 5000  # 不可达 → 极大惩罚

            # 路径长度惩罚（路径越长绕路越多）
            path_len_penalty = len(path) * GRID_CELL_SIZE * 0.5
            score += path_len_penalty

            # 守卫威胁评估
            path_cells = set(path)
            for gr in guard_rects:
                gc = self.pos_to_cell(gr.center)
                gd_to_door = math.hypot(door_center[0] - gr.centerx,
                                        door_center[1] - gr.centery)
                gd_to_runner = math.hypot(self.rect.centerx - gr.centerx,
                                          self.rect.centery - gr.centery)

                # 守卫在A*路径上 → 高威胁
                if gc in path_cells:
                    score += 300
                # 守卫靠近门（< 200px）→ 中等威胁，越近分越高
                if gd_to_door < 200:
                    score += 150 * (1 - gd_to_door / 200)
                # 守卫在囚徒和门之间（比囚徒更靠近门）→ 额外惩罚
                if gd_to_door < dist * 0.7:
                    score += 100
        return score

    def _pick_best_door(self, guard_rects, grid=None):
        """选择目标门——综合距离、路径、守卫威胁评分，选择最安全的路"""
        if len(self.door_rects) == 1:
            return self.door_rects[0].center

        door0 = self.door_rects[0].center
        door1 = self.door_rects[1].center

        # 已有目标且距门 < 120px → 冲刺阶段，不切换
        if self.door_pos:
            d_cur = math.hypot(self.rect.centerx - self.door_pos[0],
                               self.rect.centery - self.door_pos[1])
            if d_cur < 120:
                return self.door_pos

        # 对两扇门分别评分
        score0 = self._score_door(door0, guard_rects, grid)
        score1 = self._score_door(door1, guard_rects, grid)

        best = door0 if score0 <= score1 else door1

        # 已有目标且与最佳门分差 < 300 → 保持当前目标，避免反复横跳
        if self.door_pos:
            cur_score = score0 if self.door_pos == door0 else score1
            best_score = min(score0, score1)
            if abs(cur_score - best_score) < 300:
                return self.door_pos

        return best

    def update(self, walls, grid, door_rect, guard_rects=None, key_pos=None):
        self._track_position()
        self._guard_rects_cache = guard_rects or []
        self._unstuck_cooldown = max(0, self._unstuck_cooldown - 1)

        if key_pos is not None:
            self.key_pos = key_pos
        self.door_pos = self._pick_best_door(guard_rects, grid)

        # ====== 停滞惩罚：12帧不动强制冲刺 ======
        cur_cell = self.pos_to_cell(self.rect.center)
        if cur_cell == self._last_cell:
            self._stayed_frames += 1
        else:
            self._stayed_frames = 0
            self._last_cell = cur_cell
        if self._stayed_frames > 12:
            self._stayed_frames = 0
            ang = random.uniform(0, 2 * math.pi)
            self.move_with_collisions(math.cos(ang) * self.speed * 4,
                                      math.sin(ang) * self.speed * 4, walls)
            self.path = []
            self.path_index = 0
            return

        # ====== 门近距强制进入：距门 < 60px 且满足钥匙条件则直冲 ======
        if self.door_rects and (self.has_key or not self.key_required):
            for dr in self.door_rects:
                dc = dr.center
                door_dist = math.hypot(self.rect.centerx - dc[0],
                                       self.rect.centery - dc[1])
                if door_dist < 60:
                    # 直接朝门中心冲
                    dx = dc[0] - self.rect.centerx
                    dy = dc[1] - self.rect.centery
                    dist = math.hypot(dx, dy)
                    if dist > 0:
                        self.move_with_collisions(
                            (dx / dist) * self.speed * 2.5,
                            (dy / dist) * self.speed * 2.5, walls)
                    return

        # ====== 已有路径 → 沿路径走，定期重规划 ======
        if self.path and self.path_index < len(self.path):
            # ★ 距当前门 < 120px → 不重规划，只管冲向门
            if self.door_pos:
                door_dist = math.hypot(self.rect.centerx - self.door_pos[0],
                                       self.rect.centery - self.door_pos[1])
                if door_dist < 120:
                    self.follow_path(walls)
                    return
            self.replan_timer -= 1
            if self.replan_timer <= 0:
                # 重规划
                if self.door_pos:
                    new_p = self.a_star_to(self.rect.center, self.door_pos, grid,
                                           self._guard_rects_cache, block_guards=True)
                    if not new_p:
                        new_p = self.a_star_to(self.rect.center, self.door_pos, grid,
                                               self._guard_rects_cache, block_guards=False)
                    if new_p:
                        self.path = new_p
                        self.path_index = 0
                dist = 9999
                if self.door_pos:
                    dist = math.hypot(self.rect.centerx - self.door_pos[0],
                                      self.rect.centery - self.door_pos[1])
                if dist < 120:      self.replan_timer = 999  # 不会走到这里
                elif dist < 200:    self.replan_timer = 15
                elif dist < 300:    self.replan_timer = 10
                else:               self.replan_timer = self.diff_cfg["react_frames"]
            self.follow_path(walls)
            return

        # ====== 无路径：尝试规划到门 ======
        if self.door_pos:
            door_path = self.a_star_to(self.rect.center, self.door_pos, grid,
                                       self._guard_rects_cache, block_guards=True)
            if not door_path:
                door_path = self.a_star_to(self.rect.center, self.door_pos, grid,
                                           self._guard_rects_cache, block_guards=False)
            if door_path:
                self.path = door_path
                self.path_index = 0
                dist = math.hypot(self.rect.centerx - self.door_pos[0],
                                  self.rect.centery - self.door_pos[1])
                if dist < 120:      self.replan_timer = 999  # 靠近不重规划
                elif dist < 200:    self.replan_timer = 15
                elif dist < 300:    self.replan_timer = 10
                else:               self.replan_timer = self.diff_cfg["react_frames"]
                self.follow_path(walls)
                return

        # ====== 无法规划到门 → 尝试 flee ======
        if self.door_pos and guard_rects:
            evade = self.calc_flee_direction(guard_rects, flee_dist=150)
            if evade:
                fx, fy = evade
                self.path = self.a_star_to(
                    self.rect.center,
                    (self.rect.centerx + fx * 200, self.rect.centery + fy * 200),
                    grid, self._guard_rects_cache, block_guards=False)
                self.path_index = 0
                if not self.path:
                    self.direct_flee(fx, fy, walls)
                else:
                    self.follow_path(walls)
                return

        # ====== 钥匙优先 ======
        if self.key_required and not self.has_key and self.key_pos:
            if math.hypot(self.key_pos[0]-self.rect.centerx, self.key_pos[1]-self.rect.centery) <= self.speed + 8:
                self.has_key = True
                self.key_pos = None
                self.path = []
                self.path_index = 0
                return
            self.path = self.a_star_to(self.rect.center, self.key_pos, grid, self._guard_rects_cache)
            self.path_index = 0
            if self.path:
                self.follow_path(walls)
            else:
                dx = self.key_pos[0] - self.rect.centerx
                dy = self.key_pos[1] - self.rect.centery
                dist = math.hypot(dx, dy)
                if dist > 0:
                    self.move_with_collisions((dx/dist) * self.speed, (dy/dist) * self.speed, walls)
            return

        # ====== 兜底：直接朝门走 / 探索 / 随机走 ======
        if self.door_pos:
            dx = self.door_pos[0] - self.rect.centerx
            dy = self.door_pos[1] - self.rect.centery
            dist = math.hypot(dx, dy)
            if dist > 0:
                self.move_with_collisions((dx/dist) * self.speed * 2,
                                          (dy/dist) * self.speed * 2, walls)
        elif self.strategy == "explore":
            self.explore(walls, grid, door_rect)
        else:
            self.wander(walls, grid)

    def _track_position(self):
        self.stuck_positions.append(self.rect.center)
        if len(self.stuck_positions) > STUCK_DETECT_FRAMES:
            self.stuck_positions.pop(0)

    def is_stuck(self):
        if len(self.stuck_positions) < STUCK_DETECT_FRAMES:
            return False
        total = 0
        for i in range(1, len(self.stuck_positions)):
            total += math.hypot(
                self.stuck_positions[i][0] - self.stuck_positions[i-1][0],
                self.stuck_positions[i][1] - self.stuck_positions[i-1][1])
        return total < STUCK_DISTANCE_THRESHOLD

    def force_unstuck(self, walls):
        """卡死时多方向尝试跳出"""
        angles = STUCK_ESCAPE_ANGLES[:]
        random.shuffle(angles)
        for angle in angles:
            rad = math.radians(angle)
            mx = math.cos(rad) * self.speed * 3
            my = math.sin(rad) * self.speed * 3
            old = self.rect.center
            self.rect.x += mx
            collides = any(self.rect.colliderect(w) for w in walls)
            self.rect.center = old
            if not collides:
                self.move_with_collisions(mx, my, walls)
                self.last_dx = mx
                self.last_dy = my
                self.path = []
                self.path_index = 0
                self.stuck_positions.clear()
                self._consecutive_zero_move = 0
                return
        # 所有方向都被堵：随机猛冲
        angle = random.choice(STUCK_ESCAPE_ANGLES)
        rad = math.radians(angle)
        self.move_with_collisions(math.cos(rad) * self.speed * 3,
                                  math.sin(rad) * self.speed * 3, walls)
        self.path = []
        self.path_index = 0
        self.stuck_positions.clear()
        self._consecutive_zero_move = 0

    def direct_flee(self, fx, fy, walls):
        self.vx = fx * self.speed * 1.5
        self.vy = fy * self.speed * 1.5
        self.move_with_collisions(self.vx, self.vy, walls)
        self.last_dx = self.vx
        self.last_dy = self.vy

    def move_toward_door(self, walls, grid):
        """走向门——距门越近越频繁重规划，全力冲刺"""
        desperate = (self.has_key and self.door_pos and
                     math.hypot(self.rect.centerx - self.door_pos[0],
                                self.rect.centery - self.door_pos[1]) < 200)
        # 动态重规划间隔：距门越近越频繁
        door_dist = 9999
        if self.door_pos:
            door_dist = math.hypot(self.rect.centerx - self.door_pos[0],
                                   self.rect.centery - self.door_pos[1])
        if door_dist < 150:
            react = 3
        elif door_dist < 300:
            react = 8
        else:
            react = self.diff_cfg["react_frames"]
        self.replan_timer -= 1
        if not self.path or self.path_index >= len(self.path) or self.replan_timer <= 0:
            if desperate:
                old_cache = self._guard_rects_cache
                self._guard_rects_cache = []
                self.path = self.a_star_to(self.rect.center, self.door_pos, grid, [])
                self._guard_rects_cache = old_cache
            else:
                self.path = self.a_star_to(self.rect.center, self.door_pos, grid, self._guard_rects_cache)
            self.path_index = 0
            self.replan_timer = react
        self.follow_path(walls)
        if not self.path:
            dx = self.door_pos[0] - self.rect.centerx
            dy = self.door_pos[1] - self.rect.centery
            dist = math.hypot(dx, dy)
            if dist > 0:
                boost = 2.0 if desperate else (1.5 if door_dist < 250 else 1.0)
                self.move_with_collisions(
                    (dx / dist) * self.speed * boost,
                    (dy / dist) * self.speed * boost, walls)
                self.last_dx = dx
                self.last_dy = dy

    def explore(self, walls, grid, door_rect):
        # 检查是否已经能看见任一扇门
        if not self.discovered_door and self.door_rects:
            for dr in self.door_rects:
                dc = dr.center
                if math.hypot(dc[0]-self.rect.centerx, dc[1]-self.rect.centery) <= self.vision_radius:
                    self.discovered_door = True
                    self.door_pos = dc
                    return
        # 单个 door_rect 参数兼容
        if not self.discovered_door and door_rect:
            dc = door_rect.center
            if math.hypot(dc[0]-self.rect.centerx, dc[1]-self.rect.centery) <= self.vision_radius:
                self.discovered_door = True
                self.door_pos = dc
                return
        self.explore_timer -= 1
        if (self.explore_target is None or self.explore_timer <= 0 or
            self.has_reached(self.explore_target)):
            self.explore_target = self.pick_explore_target(grid)
            self.explore_timer = random.randint(30, 90)
            if self.explore_target:
                self.path = self.a_star_to(self.rect.center, self.explore_target, grid, self._guard_rects_cache)
                self.path_index = 0
        self.follow_path(walls)
        for wall in walls:
            if math.hypot(wall.centerx - self.rect.centerx,
                          wall.centery - self.rect.centery) <= self.vision_radius:
                if wall not in self.known_walls:
                    self.known_walls.append(wall)

    def pick_explore_target(self, grid):
        """选择探索目标——偏向地图边缘（门可能在两端）"""
        if not grid:
            return (random.randint(50, SCREEN_WIDTH - 50),
                    random.randint(50, SCREEN_HEIGHT - 50))
        cols, rows = len(grid[0]), len(grid)
        # 偏向水平方向探索（门在左右两端）
        for _ in range(30):
            # 70%概率偏水平方向，30%概率任意方向
            if random.random() < 0.7:
                # 选左或右
                side = random.choice([0, 1])
                tx = random.randint(20, 80) if side == 0 else random.randint(SCREEN_WIDTH-80, SCREEN_WIDTH-20)
                ty = random.randint(50, SCREEN_HEIGHT-50)
            else:
                tx = random.randint(50, SCREEN_WIDTH-50)
                ty = random.randint(50, SCREEN_HEIGHT-50)
            gc = (int(tx // GRID_CELL_SIZE), int(ty // GRID_CELL_SIZE))
            if 0 <= gc[0] < cols and 0 <= gc[1] < rows and grid[gc[1]][gc[0]] == 0:
                return (tx, ty)
        return (random.randint(50, SCREEN_WIDTH - 50),
                random.randint(50, SCREEN_HEIGHT - 50))

    def wander(self, walls, grid):
        if not self.path or self.path_index >= len(self.path):
            target = (random.randint(50, SCREEN_WIDTH - 50),
                      random.randint(50, SCREEN_HEIGHT - 50))
            self.path = self.a_star_to(self.rect.center, target, grid, self._guard_rects_cache)
            self.path_index = 0
        self.follow_path(walls)
        # A* 无路径时直接随机走
        if not self.path:
            ang = random.uniform(0, 2 * math.pi)
            self.move_with_collisions(math.cos(ang) * self.speed,
                                      math.sin(ang) * self.speed, walls)

    def calc_flee_direction(self, guard_rects, flee_dist=120):
        """计算逃离最近守卫的方向——flee_dist为触发距离"""
        flee_dx, flee_dy = 0.0, 0.0
        close_any = False
        for gr in guard_rects:
            dx = self.rect.centerx - gr.centerx
            dy = self.rect.centery - gr.centery
            dist = math.hypot(dx, dy)
            if dist < flee_dist and dist > 0:
                close_any = True
                weight = (flee_dist - dist) / flee_dist
                flee_dx += (dx / dist) * weight
                flee_dy += (dy / dist) * weight
        if not close_any:
            return None
        norm = math.hypot(flee_dx, flee_dy)
        # 若合成向量过小（对称守卫），通过采样离群方向选择最优逃跑方向
        if norm < 0.1:
            best = None
            best_score = -1
            # 采样 8 个方向，选择能最大化最小到守卫距离的方向
            for i in range(8):
                angle = i * math.pi / 4
                sx = math.cos(angle)
                sy = math.sin(angle)
                tx = self.rect.centerx + sx * 220
                ty = self.rect.centery + sy * 220
                min_dist = min(math.hypot(tx - g.centerx, ty - g.centery) for g in guard_rects)
                if min_dist > best_score:
                    best_score = min_dist
                    best = (sx, sy)
            if best:
                return best
            return None
        return (flee_dx / norm, flee_dy / norm)

    def _guard_penalty(self, cell):
        """监管惩罚 + 停滞惩罚——越近门越忽略守卫，有钥匙时极激进"""
        guards = self._guard_rects_cache
        if not guards:
            return 0
        cx = cell[0] * GRID_CELL_SIZE + GRID_CELL_SIZE // 2
        cy = cell[1] * GRID_CELL_SIZE + GRID_CELL_SIZE // 2

        # ====== 停滞惩罚：返回当前格子则重罚 ======
        current_cell = self.pos_to_cell(self.rect.center)
        if cell == current_cell:
            return min(200, 30 + self._stayed_frames * 5)

        # 距门距离：越近越无视守卫
        door_dist = 9999
        if self.door_pos:
            door_dist = math.hypot(self.rect.centerx - self.door_pos[0],
                                   self.rect.centery - self.door_pos[1])
        # 动态半径和最大值：距门越近越小，有钥匙时极小
        if self.has_key:
            radius = GUARD_PENALTY_RADIUS * 0.4
            max_pen = max(3, int(GUARD_PENALTY_MAX * 0.2))
        elif door_dist < 250:
            t = door_dist / 250
            radius = GUARD_PENALTY_RADIUS * (0.5 + t * 0.5)
            max_pen = max(5, int(GUARD_PENALTY_MAX * (0.3 + t * 0.7)))
        else:
            radius = GUARD_PENALTY_RADIUS
            max_pen = GUARD_PENALTY_MAX
        min_dist = float('inf')
        for gr in guards:
            guard_dist_to_runner = math.hypot(gr.centerx - self.rect.centerx,
                                              gr.centery - self.rect.centery)
            if guard_dist_to_runner > self.vision_radius:
                continue
            d = math.hypot(cx - gr.centerx, cy - gr.centery)
            if d < min_dist:
                min_dist = d
        if min_dist >= radius:
            return 0
        ratio = 1.0 - min_dist / radius
        return int(ratio * ratio * max_pen)

    def a_star_to(self, start_pos, goal_pos, grid, guard_rects=None, block_guards=True):
        """A* 寻路——block_guards=True 时将守卫占用的网格视为障碍物"""
        if grid is None:
            return []
        self._guard_rects_cache = guard_rects or []
        start = self.pos_to_cell(start_pos)
        goal = self.pos_to_cell(goal_pos)
        cols, rows = len(grid[0]), len(grid)

        # 预计算守卫占用的格子集合（当 block_guards=True 时）
        guard_cells = set()
        if block_guards and guard_rects:
            for gr in guard_rects:
                gc = self.pos_to_cell(gr.center)
                # 标记守卫所在格及其4邻域
                for dx, dy in [(0,0),(1,0),(-1,0),(0,1),(0,-1)]:
                    nx, ny = gc[0]+dx, gc[1]+dy
                    if 0 <= nx < cols and 0 <= ny < rows:
                        guard_cells.add((nx, ny))
        # 确保囚徒自身格子不被阻塞
        runner_cell = self.pos_to_cell(start_pos)
        guard_cells.discard(runner_cell)

        def is_walkable(cell):
            cx, cy = cell
            if not (0 <= cx < cols and 0 <= cy < rows):
                return False
            if grid[cy][cx] != 0:
                return False
            if block_guards and cell in guard_cells:
                return False
            return True

        # 目标格不可达 → BFS 找最近可达格
        if not is_walkable(goal):
            q = deque([goal])
            visited = {goal}
            found = None
            while q:
                cur = q.popleft()
                if is_walkable(cur):
                    found = cur; break
                for dx, dy in [(1,0),(-1,0),(0,1),(0,-1)]:
                    nx, ny = cur[0]+dx, cur[1]+dy
                    if 0 <= nx < cols and 0 <= ny < rows and (nx, ny) not in visited:
                        visited.add((nx, ny)); q.append((nx, ny))
            if found:
                goal = found
            else:
                return []

        # 起始格不可达 → BFS 找最近可达格
        if not is_walkable(start):
            q = deque([start])
            visited = {start}
            found = None
            while q:
                cur = q.popleft()
                if is_walkable(cur):
                    found = cur; break
                for dx, dy in [(1,0),(-1,0),(0,1),(0,-1)]:
                    nx, ny = cur[0]+dx, cur[1]+dy
                    if 0 <= nx < cols and 0 <= ny < rows and (nx, ny) not in visited:
                        visited.add((nx, ny)); q.append((nx, ny))
            if found:
                start = found
            else:
                return []

        def h(a, b):
            return abs(a[0]-b[0]) + abs(a[1]-b[1])

        open_set = []
        heapq.heappush(open_set, (h(start, goal), 0, start))
        came_from = {start: None}
        g_score = {start: 0}
        # 缓存每个格子的惩罚值避免重复计算
        penalty_cache = {}
        iterations = 0

        while open_set and iterations < A_STAR_MAX_ITERATIONS:
            iterations += 1
            _, cur_cost, cur = heapq.heappop(open_set)
            if cur == goal:
                break
            for dx, dy in [(1,0),(-1,0),(0,1),(0,-1)]:
                nx, ny = cur[0]+dx, cur[1]+dy
                if not is_walkable((nx, ny)):
                    continue
                # 监管惩罚：越近权重越大
                key = (nx, ny)
                if key not in penalty_cache:
                    penalty_cache[key] = self._guard_penalty(key)
                penalty = penalty_cache[key]
                g = cur_cost + 1 + penalty
                if g < g_score.get(key, float('inf')):
                    g_score[key] = g
                    heapq.heappush(open_set, (g + h(key, goal), g, key))
                    came_from[key] = cur

        if goal not in came_from:
            return []

        path = []
        node = goal
        while node is not None:
            path.append(node)
            node = came_from[node]
        return list(reversed(path))

    def follow_path(self, walls):
        """沿A*路径移动——撞墙时减速尝试，不轻易清空路径"""
        if not self.path or self.path_index >= len(self.path):
            return

        if self.is_stuck():
            self.force_unstuck(walls)
            return

        tc = self.path[self.path_index]
        tx = tc[0] * GRID_CELL_SIZE + GRID_CELL_SIZE // 2
        ty = tc[1] * GRID_CELL_SIZE + GRID_CELL_SIZE // 2
        dx = tx - self.rect.centerx
        dy = ty - self.rect.centery
        dist = math.hypot(dx, dy)
        mx = (dx / dist) * self.speed if dist > 0 else 0
        my = (dy / dist) * self.speed if dist > 0 else 0

        # 到达当前节点 → 前进到下一个
        if dist <= self.speed + 4:
            self.rect.center = (tx, ty)
            self.path_index += 1
            self._consecutive_zero_move = 0
            self.vx = mx
            self.vy = my
            return

        old = self.rect.center
        self.move_with_collisions(mx, my, walls)
        moved = math.hypot(self.rect.centerx - old[0], self.rect.centery - old[1])

        if moved < 0.5:
            # 撞墙不跳过节点，改用更小速度持续尝试
            self._consecutive_zero_move += 1
            # 尝试沿墙面45度方向推进
            if self._consecutive_zero_move > 3:
                # 尝试偏移方向（优先垂直方向推进）
                if abs(dx) > abs(dy):
                    self.move_with_collisions(0, self.speed * 0.7 if dy >= 0 else -self.speed * 0.7, walls)
                else:
                    self.move_with_collisions(self.speed * 0.7 if dx >= 0 else -self.speed * 0.7, 0, walls)
            # 连续 15 帧撞墙才跳过节点
            if self._consecutive_zero_move >= 15:
                self.path_index += 1
                self._consecutive_zero_move = 0
        else:
            self._consecutive_zero_move = 0
            self.last_dx = mx
            self.last_dy = my

    def move_with_collisions(self, mx, my, walls):
        self.vx = mx
        self.vy = my
        self.rect.x += mx
        for wall in walls:
            if self.rect.colliderect(wall):
                if mx > 0:
                    self.rect.right = wall.left
                elif mx < 0:
                    self.rect.left = wall.right
        self.rect.y += my
        for wall in walls:
            if self.rect.colliderect(wall):
                if my > 0:
                    self.rect.bottom = wall.top
                elif my < 0:
                    self.rect.top = wall.bottom
        self.rect.clamp_ip(pygame.Rect(0, 0, SCREEN_WIDTH, SCREEN_HEIGHT))

    def pos_to_cell(self, pos):
        return (int(pos[0] // GRID_CELL_SIZE), int(pos[1] // GRID_CELL_SIZE))

    def has_reached(self, pos, thresh=20):
        if not pos:
            return False
        return math.hypot(pos[0] - self.rect.centerx, pos[1] - self.rect.centery) <= thresh

    def draw(self, screen):
        # 身体
        pygame.draw.ellipse(screen, SHADOW_COLOR, self.rect.move(3, 4))
        pygame.draw.ellipse(screen, self.color, self.rect)
        pygame.draw.ellipse(screen, WHITE, self.rect.inflate(-8, -8))
        center = self.rect.center
        pygame.draw.circle(screen, BLACK, (center[0] - 4, center[1] - 3), 3)
        pygame.draw.circle(screen, BLACK, (center[0] + 4, center[1] - 3), 3)

        # 视野绘制
        if self.vision_radius < 5000:
            surf = pygame.Surface((SCREEN_WIDTH, SCREEN_HEIGHT), pygame.SRCALPHA)
            if self.vision_shape == "圆形":
                pygame.draw.circle(surf, (0, 200, 100, 40), self.rect.center, int(self.vision_radius))
                pygame.draw.circle(surf, (0, 200, 100, 80), self.rect.center, int(self.vision_radius), 2)
            else:
                # 扇形视野——朝向移动方向
                if self.last_dx != 0 or self.last_dy != 0:
                    direction_angle = math.degrees(math.atan2(self.last_dy, self.last_dx))
                    view_angle = 90
                    start_angle = math.radians(direction_angle - view_angle / 2)
                    end_angle = math.radians(direction_angle + view_angle / 2)
                    points = [self.rect.center]
                    angle = start_angle
                    while angle <= end_angle:
                        x = self.rect.centerx + self.vision_radius * math.cos(angle)
                        y = self.rect.centery + self.vision_radius * math.sin(angle)
                        points.append((x, y))
                        angle += math.radians(5)
                    if len(points) > 2:
                        pygame.draw.polygon(surf, (0, 200, 100, 40), points)
                        pygame.draw.polygon(surf, (0, 200, 100), points, 1)
            screen.blit(surf, (0, 0))

        # 路径绘制（缓存更新，仅在路径变化时重建点列表）
        level = AIRunner.path_draw_level if AIRunner.path_draw_level > 0 else (1 if AIRunner.show_path else 0)
        if level > 0 and self.path:
            sig = tuple(self.path)
            if sig != self._last_path_sig:
                self._last_path_sig = sig
                self.path_render_points = [
                    (cell[0] * GRID_CELL_SIZE + GRID_CELL_SIZE // 2,
                     cell[1] * GRID_CELL_SIZE + GRID_CELL_SIZE // 2)
                    for cell in self.path
                ]
            pts = self.path_render_points
            if level == 1 and len(pts) > 1:
                pygame.draw.lines(screen, (20, 20, 20), False, pts, 6)
                pygame.draw.lines(screen, (255, 200, 40), False, pts, 3)
            if level >= 2:
                for pt in pts:
                    pygame.draw.circle(screen, (20, 20, 20), pt, 6)
                    pygame.draw.circle(screen, (255, 200, 40), pt, 4)


# ============================================================
#  RL 强化学习囚徒 —— 加载 PPO 模型，适配游戏连续坐标
# ============================================================
class RLRunner:
    """封装 Stable-Baselines3 PPO 模型，提供与 AIRunner 兼容的接口"""
    def __init__(self, x, y, door_rects, model_path="runner_enhanced.zip",
                 key_required=False, key_pos=None):
        import numpy as np
        from stable_baselines3 import PPO
        import os
        self.np = np
        # 若 model_path 是相对路径，相对于本脚本所在目录
        if not os.path.isabs(model_path):
            model_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), model_path)
        self.rect = pygame.Rect(x, y, PLAYER_SIZE, PLAYER_SIZE)
        self.color = (100, 180, 255)
        self.vx = 0
        self.vy = 0
        self.last_dx = 1
        self.last_dy = 0
        self.door_rects = door_rects or []
        self.door_pos = self.door_rects[0].center if self.door_rects else None
        self.discovered_door = True
        self.strategy = "rl"
        self.has_key = False
        self.key_required = key_required
        self.key_pos = key_pos
        self.speed = RUNNER_SPEED_BASE
        self.vision_radius = 9999
        self.vision_shape = "圆形"
        self.path = []
        self.path_index = 0
        self.diff_cfg = {"react_frames": 5}
        self._guard_rects_cache = []
        # RL 网格参数
        self._rl_grid = 15
        # 帧计数器：每 RL_STEP_FRAMES 帧推理一次，模拟一步一个格子
        self._step_counter = 0
        self._rl_step_frames = max(1, int(GRID_CELL_SIZE / self.speed))  # ~8帧
        self._current_action = None  # 当前持续执行的动作
        # 加载模型
        try:
            self.model = PPO.load(model_path)
            self._obs_dim = self.model.observation_space.shape[0]
            print(f"[RLRunner] 模型加载成功: {model_path} (obs_dim={self._obs_dim})")
        except Exception as e:
            print(f"[RLRunner] 模型加载失败: {e}，回退到随机动作")
            self.model = None
            self._obs_dim = 30
        self._action_map = [(0, -1), (0, 1), (-1, 0), (1, 0)]
        self._stuck_frames = 0

    def get_pos(self):
        return self.rect.center

    # ---------- 坐标转换 ----------
    def _pos_to_grid(self, pos):
        gx = int(pos[0] / SCREEN_WIDTH * self._rl_grid)
        gy = int(pos[1] / SCREEN_HEIGHT * self._rl_grid)
        return (max(0, min(self._rl_grid - 1, gx)),
                max(0, min(self._rl_grid - 1, gy)))

    # ---------- 虚拟 15×15 网格构建 ----------
    def _build_rl_grid(self, walls):
        """将游戏墙体映射到 15×15 虚拟网格供射线检测使用"""
        g = self._rl_grid
        rl_grid = [[0 for _ in range(g)] for _ in range(g)]
        # 标记边界
        for i in range(g):
            rl_grid[0][i] = 1
            rl_grid[g - 1][i] = 1
            rl_grid[i][0] = 1
            rl_grid[i][g - 1] = 1
        # 映射每个墙体 rect 到 15×15 网格
        cell_w = SCREEN_WIDTH / g
        cell_h = SCREEN_HEIGHT / g
        for wall in walls:
            left = int(wall.left / cell_w)
            right = int(wall.right / cell_w)
            top = int(wall.top / cell_h)
            bottom = int(wall.bottom / cell_h)
            for gy in range(max(0, top), min(g, bottom + 1)):
                for gx in range(max(0, left), min(g, right + 1)):
                    rl_grid[gy][gx] = 1
        return rl_grid

    # ---------- 射线检测 ----------
    def _raycast(self, dx, dy, max_dist=8, rl_grid=None):
        """在 15×15 虚拟网格上做射线检测"""
        if rl_grid is None:
            return 1.0
        g = self._rl_grid
        gx, gy = self._pos_to_grid(self.rect.center)
        for d in range(1, max_dist + 1):
            nx, ny = gx + dx * d, gy + dy * d
            if not (0 <= nx < g and 0 <= ny < g):
                return d / max_dist
            if rl_grid[ny][nx] != 0:
                return d / max_dist
        return 1.0

    # ---------- 构建观测 ----------
    def _build_obs(self, guard_rects, rl_grid):
        np = self.np
        rl = self._rl_grid

        def norm(p):
            return (p[0] / (rl - 1), p[1] / (rl - 1))

        rg = self._pos_to_grid(self.rect.center)

        sorted_guards = sorted(
            guard_rects or [],
            key=lambda g: math.hypot(g.centerx - self.rect.centerx,
                                     g.centery - self.rect.centery)
        )
        g1 = self._pos_to_grid(sorted_guards[0].center) if len(sorted_guards) > 0 else (0, 0)
        g2 = self._pos_to_grid(sorted_guards[1].center) if len(sorted_guards) > 1 else (0, 0)
        g3 = self._pos_to_grid(sorted_guards[2].center) if len(sorted_guards) > 2 else (0, 0)

        d1 = self._pos_to_grid(self.door_rects[0].center) if len(self.door_rects) > 0 else (rl - 1, rl // 2)
        d2 = self._pos_to_grid(self.door_rects[1].center) if len(self.door_rects) > 1 else (0, rl // 2)

        dirs = [(0, -1), (0, 1), (-1, 0), (1, 0),
                (-1, -1), (1, -1), (-1, 1), (1, 1)]
        rays = [self._raycast(dx, dy, rl_grid=rl_grid) for dx, dy in dirs]

        base = np.array([
            norm(rg)[0], norm(rg)[1],
            norm(g1)[0], norm(g1)[1],
            norm(g2)[0], norm(g2)[1],
        ], dtype=np.float32)

        if self._obs_dim >= 30:
            # 新模型 30 维：3 guards + 2 doors + rays + padding
            extra = np.array([
                norm(g3)[0], norm(g3)[1],
                norm(d1)[0], norm(d1)[1],
                norm(d2)[0], norm(d2)[1],
            ], dtype=np.float32)
            obs = np.concatenate([base, extra, rays, np.zeros(10, dtype=np.float32)])
        else:
            # 旧模型 18 维：2 guards + 2 doors + rays
            base2 = np.array([
                norm(d1)[0], norm(d1)[1],
                norm(d2)[0], norm(d2)[1],
            ], dtype=np.float32)
            obs = np.concatenate([base, base2, rays])
        return obs[:self._obs_dim]

    # ---------- 更新 ----------
    def update(self, walls, grid, door_rect, guard_rects=None, key_pos=None):
        if self.model is None:
            self._random_move(walls)
            return

        if key_pos is not None:
            self.key_pos = key_pos
        self._guard_rects_cache = guard_rects or []

        # ★ 动态更新目标门：选离自己最近的门（让守卫能正确拦截）
        if self.door_rects:
            d0 = math.hypot(self.rect.centerx - self.door_rects[0].centerx,
                            self.rect.centery - self.door_rects[0].centery)
            d1 = math.hypot(self.rect.centerx - self.door_rects[1].centerx,
                            self.rect.centery - self.door_rects[1].centery)
            self.door_pos = self.door_rects[0].center if d0 <= d1 else self.door_rects[1].center

        # 每 RL_STEP_FRAMES 帧推理一次（模拟训练时一步一个格子）
        self._step_counter += 1
        if self._step_counter >= self._rl_step_frames or self._current_action is None:
            self._step_counter = 0
            rl_grid = self._build_rl_grid(walls)
            obs = self._build_obs(guard_rects, rl_grid)
            action, _states = self.model.predict(obs, deterministic=False)
            self._current_action = int(action)

        dx, dy = self._action_map[self._current_action]
        mx = dx * self.speed
        my = dy * self.speed

        old = self.rect.center
        self.move_with_collisions(mx, my, walls)
        moved = math.hypot(self.rect.centerx - old[0], self.rect.centery - old[1])

        if moved < 0.5:
            self._stuck_frames += 1
            if self._stuck_frames > 8:
                # 卡死：切换动作
                self._current_action = (self._current_action + 2) % 4  # 反向
                self._step_counter = 0
                self._stuck_frames = 0
                ang = random.uniform(0, 2 * math.pi)
                self.move_with_collisions(math.cos(ang) * self.speed * 3,
                                          math.sin(ang) * self.speed * 3, walls)
        else:
            self._stuck_frames = 0
            self.last_dx = mx
            self.last_dy = my

    def _random_move(self, walls):
        ang = random.uniform(0, 2 * math.pi)
        self.move_with_collisions(math.cos(ang) * self.speed,
                                  math.sin(ang) * self.speed, walls)

    def move_with_collisions(self, mx, my, walls):
        self.vx = mx
        self.vy = my
        self.rect.x += mx
        for wall in walls:
            if self.rect.colliderect(wall):
                if mx > 0:
                    self.rect.right = wall.left
                elif mx < 0:
                    self.rect.left = wall.right
        self.rect.y += my
        for wall in walls:
            if self.rect.colliderect(wall):
                if my > 0:
                    self.rect.bottom = wall.top
                elif my < 0:
                    self.rect.top = wall.bottom
        self.rect.clamp_ip(pygame.Rect(0, 0, SCREEN_WIDTH, SCREEN_HEIGHT))

    def draw(self, screen):
        # 身体（蓝色调 + RL 标记）
        body_rect = self.rect.inflate(2, 2)
        pygame.draw.ellipse(screen, (20, 40, 80), body_rect.move(3, 4))
        pygame.draw.ellipse(screen, self.color, body_rect)
        pygame.draw.ellipse(screen, WHITE, body_rect.inflate(-8, -8))
        center = self.rect.center
        pygame.draw.circle(screen, BLACK, (center[0] - 4, center[1] - 3), 3)
        pygame.draw.circle(screen, BLACK, (center[0] + 4, center[1] - 3), 3)
        # RL 标识
        font = pygame.font.Font(None, 16)
        label = font.render("RL", True, (255, 255, 0))
        screen.blit(label, (self.rect.x - 4, self.rect.y - 18))
