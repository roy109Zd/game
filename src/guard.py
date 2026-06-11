import pygame
import math
import heapq
import random
from collections import deque
from settings import *

class Guard:
    show_path = False  # 全局开关：是否绘制守卫路径
    def __init__(self, x, y, patrol_points, level=1, vision_shape="扇形", chase_speeds=None,
                 role="chase"):
        self.rect = pygame.Rect(x, y, GUARD_SIZE, GUARD_SIZE)
        self.color = RED
        self.patrol_points = patrol_points
        self.current_target_idx = 0
        self.level = level
        self.vision_shape = vision_shape
        self.chase_speeds = chase_speeds if chase_speeds else GUARD_CHASE_SPEEDS
        self.role = role  # "chase"=追击(直接追), "intercept"=截击(预测拦截)
        self.state = "patrol"
        self.idle_mode = "random"
        self.idle_timer = random.randint(GUARD_IDLE_SWITCH // 3, GUARD_IDLE_SWITCH // 2)
        self.spin_angle = 0
        self.speed = GUARD_PATROL_SPEED
        self.search_timer = 0
        self.last_seen_pos = None
        self.last_heard_pos = None
        self.memory_pos = None
        self.memory_timer = 0
        self.chase_linger_timer = 0
        self.search_phase = 0
        self.search_center = None
        self.search_spin_angle = 0
        self.suspicion_level = 0
        self.last_dx = 1
        self.last_dy = 0
        self.path = []
        self.path_index = 0
        self.stuck_positions = []
        self.stuck_escape_angle = None
        self._cooldown_frame = 0  # 协同更新冷却
        self._path_cooldown = 0   # A* 冷却帧，避免多守卫同时计算
        self._intercept_refresh = 0  # 拦截路径刷新冷却
        # 初始探索：游戏开始后前几秒走遍地图
        self._exploration_phase = True
        self._exploration_frames = random.randint(180, 360)  # 3~6秒探索期
        self._exploration_waypoints = []
        self._guard_last_cell = None
        self._guard_stayed_frames = 0
        self._wall_bump_frames = 0      # 撞墙计数器

    # ---------- 卡死检测 ----------
    def _track_position(self):
        self.stuck_positions.append(self.rect.center)
        if len(self.stuck_positions) > STUCK_DETECT_FRAMES:
            self.stuck_positions.pop(0)

    def _is_stuck(self):
        if len(self.stuck_positions) < STUCK_DETECT_FRAMES:
            return False
        total = 0
        for i in range(1, len(self.stuck_positions)):
            total += math.hypot(
                self.stuck_positions[i][0] - self.stuck_positions[i-1][0],
                self.stuck_positions[i][1] - self.stuck_positions[i-1][1])
        return total < STUCK_DISTANCE_THRESHOLD

    def _force_unstuck(self, walls):
        angle = self.stuck_escape_angle or random.choice(STUCK_ESCAPE_ANGLES)
        rad = math.radians(angle)
        mx = math.cos(rad) * self.speed * 3
        my = math.sin(rad) * self.speed * 3
        self.move_with_collisions(mx, my, walls)
        self.last_dx = mx
        self.last_dy = my
        self.path = []
        self.path_index = 0
        self.stuck_escape_angle = (angle + 60) % 360
        self.stuck_positions.clear()

    # ---------- 主更新（已拆分） ----------
    def update(self, target, walls, grid, all_guards=None):
        self._track_position()
        # 守卫重叠排斥：仅在巡逻时推开，追逐时不干扰
        if all_guards and self.state not in ("chase", "hear"):
            repel_dx, repel_dy = 0.0, 0.0
            for other in all_guards:
                if other is self:
                    continue
                dx = self.rect.centerx - other.rect.centerx
                dy = self.rect.centery - other.rect.centery
                dist = math.hypot(dx, dy)
                if 0 < dist < 80:
                    weight = (80 - dist) / 80
                    repel_dx += (dx / dist) * weight
                    repel_dy += (dy / dist) * weight
            if math.hypot(repel_dx, repel_dy) > 0.1:
                norm = math.hypot(repel_dx, repel_dy)
                repel_dx = (repel_dx / norm) * self.speed * 0.3
                repel_dy = (repel_dy / norm) * self.speed * 0.3
                self.move_with_collisions(repel_dx, repel_dy, walls)
        # ★ 视野共享（全等级通用）：任何队友看到目标 → 所有守卫都知道位置并进入追逐
        if all_guards:
            for other in all_guards:
                if other is self:
                    continue
                if other.last_seen_pos and self.state != "chase":
                    self.last_seen_pos = other.last_seen_pos
                    self.memory_pos = other.last_seen_pos
                    self.start_chase_direct(other.last_seen_pos)
                    return

        if self.state == "patrol":
            self._update_patrol(target, walls, grid)
        elif self.state == "hear":
            self._update_hear(target, walls, grid)
        elif self.state == "chase":
            self._update_chase(target, walls, grid)
        elif self.state == "search":
            self._update_search(target, walls, grid)
        elif self.state == "move_to_memory":
            self._update_memory(target, walls, grid)

    # 兼容旧接口：提供 _handle_* 名称别名
    def _handle_patrol(self, target, walls, grid):
        return self._update_patrol(target, walls, grid)

    def _handle_hear(self, target, walls, grid):
        return self._update_hear(target, walls, grid)

    def _handle_chase(self, target, walls, grid=None):
        return self._update_chase(target, walls, grid)

    def _handle_search(self, target, walls, grid):
        return self._update_search(target, walls, grid)

    def _update_patrol(self, target, walls, grid):
        if self.can_see_player(target):
            self.start_chase(target)
        elif self.can_hear_player(target):
            self.start_hear(target, grid)
        else:
            self.patrol_move(walls, grid)

    def _update_hear(self, target, walls, grid):
        if self.can_see_player(target):
            self.start_chase(target)
            return
        # 只要有持续声音，就不断更新目标和路径，一直追过去
        if self.can_hear_player(target):
            new_heard_pos = target.get_pos()
            if self.last_heard_pos != new_heard_pos or not self.path:
                self.last_heard_pos = new_heard_pos
                self.compute_path_to(self.last_heard_pos, grid)
            self.speed = GUARD_HEARING_SPEED
        if self.last_heard_pos:
            if not self.has_reached_target(self.last_heard_pos):
                if self.path and self.path_index < len(self.path):
                    self.follow_path(walls, grid)
                else:
                    self.direct_move_toward(self.last_heard_pos, walls)
                if not self.path or self.path_index >= len(self.path):
                    self.compute_path_to(self.last_heard_pos, grid)
            else:
                # 到达声源但没看到人 → 立即进入搜索
                self.enter_search()

    def _compute_intercept(self, target, grid):
        """智能拦截：预测囚徒目标门，计算拦截路径点（仅 role="intercept" 时生效）"""
        if self.role != "intercept":
            return None
        # 判断囚徒的目标门——同时考虑 door_pos 和实际位置
        runner_pos = target.get_pos()
        target_door = None
        door_rects = getattr(target, 'door_rects', None)
        if door_rects:
            # 选离囚徒最近的门（RL囚徒door_pos可能不更新，以实际位置为准）
            doors = [dr.center for dr in door_rects]
            dists = [math.hypot(runner_pos[0]-d[0], runner_pos[1]-d[1]) for d in doors]
            # 配合 door_pos 做综合判断
            dp = getattr(target, 'door_pos', None)
            if dp and dp in doors:
                idx = doors.index(dp)
                # 如果door_pos指向的门比另一扇门远很多，选近的门
                other_idx = 1 - idx
                if dists[other_idx] < dists[idx] * 0.5:
                    target_door = doors[other_idx]
                else:
                    target_door = dp
            else:
                target_door = doors[0] if dists[0] <= dists[1] else doors[1]
        elif hasattr(target, 'door_pos') and target.door_pos:
            target_door = target.door_pos
        if not target_door:
            return None
        # 囚徒到目标门的距离
        dx = target_door[0] - target.rect.centerx
        dy = target_door[1] - target.rect.centery
        door_dist = math.hypot(dx, dy)
        if door_dist < 100:  # 已经在门口，直接追
            return None
        # 拦截点：在囚徒到门的路径上
        ratio = {1: 0.60, 2: 0.45, 3: 0.30}.get(self.level, 0.50)
        ix = target.rect.centerx + dx * ratio
        iy = target.rect.centery + dy * ratio
        return (max(0, min(SCREEN_WIDTH, ix)), max(0, min(SCREEN_HEIGHT, iy)))

    def _update_chase(self, target, walls, grid):
        if self.can_see_player(target):
            self.last_seen_pos = target.get_pos()
            self.memory_pos = target.get_pos()
            self.chase_linger_timer = 0
            # ★ 智能拦截模式：预测囚徒路线并提前拦截
            intercept_pt = self._compute_intercept(target, grid)
            if intercept_pt:
                self._intercept_refresh -= 1
                if not self.path or self.path_index >= len(self.path) or self._intercept_refresh <= 0:
                    self.compute_path_to(intercept_pt, grid)
                    self._intercept_refresh = 12
                if self.path and self.path_index < len(self.path):
                    self.follow_path(walls, grid)
                else:
                    self.direct_move_toward(intercept_pt, walls)
                return
            # 普通追逐
            self.chase_move(target, walls, grid)
        elif self.chase_linger_timer < GUARD_CHASE_LINGER_FRAMES:
            # 丢失视野但还在追猎期 → 移动到最后看见的位置
            self.chase_linger_timer += 1
            if self.last_seen_pos:
                self.direct_move_toward(self.last_seen_pos, walls)
            self.spin_angle = (self.spin_angle + 15) % 360
            if self.can_see_player(target):
                self.chase_linger_timer = 0
                self.last_seen_pos = target.get_pos()
                self.memory_pos = target.get_pos()
        else:
            self.enter_search()

    def _update_search(self, target, walls, grid):
        self.search_move(walls, grid)
        if self.can_see_player(target):
            self.start_chase(target)
        self.search_timer -= 1
        if self.search_timer <= 0:
            self.finish_search()

    def _update_memory(self, target, walls, grid):
        self.move_to_memory_update(walls, grid)
        if self.can_see_player(target):
            self.start_chase(target)

    # ---------- 状态转换与核心行为 ----------
    def start_chase(self, target):
        self.state = "chase"
        self.last_seen_pos = target.get_pos()
        self.memory_pos = target.get_pos()
        self.chase_linger_timer = 0
        level_idx = min(self.level - 1, len(self.chase_speeds) - 1)
        self.speed = self.chase_speeds[level_idx]
        self.path = []          # ★ 清空旧巡逻路径，防止追随时走回头路
        self.path_index = 0

    def start_chase_direct(self, pos):
        """直接从已知位置进入追逐（视野共享用）"""
        self.state = "chase"
        self.last_seen_pos = pos
        self.memory_pos = pos
        self.chase_linger_timer = 0
        level_idx = min(self.level - 1, len(self.chase_speeds) - 1)
        self.speed = self.chase_speeds[level_idx]
        self.path = []

    def start_hear(self, target, grid):
        self.state = "hear"
        self.last_heard_pos = target.get_pos()
        self.speed = GUARD_HEARING_SPEED
        dx = self.last_heard_pos[0] - self.rect.centerx
        dy = self.last_heard_pos[1] - self.rect.centery
        if dx != 0 or dy != 0:
            self.last_dx = dx
            self.last_dy = dy
        self.compute_path_to(self.last_heard_pos, grid)

    def enter_search(self):
        self.state = "search"
        self.search_timer = GUARD_SEARCH_DURATION
        self.speed = GUARD_PATROL_SPEED
        self.search_phase = 0
        self.search_center = self.last_seen_pos or self.last_heard_pos or self.rect.center
        self.search_spin_angle = 0

    def finish_search(self):
        memory_chance = GUARD_MEMORY_CHANCE
        if self.level >= 2:
            memory_chance = min(0.8, memory_chance + 0.2)
        if self.level >= 3:
            memory_chance = min(0.9, memory_chance + 0.3)
        if self.memory_pos and random.random() < memory_chance:
            self.state = "move_to_memory"
            self.memory_timer = GUARD_MEMORY_CHECK_DURATION
            self.speed = GUARD_PATROL_SPEED
        else:
            self.state = "patrol"
            self.speed = GUARD_PATROL_SPEED
            self.path = []
            self.path_index = 0
            self.memory_pos = None

    def move_to_memory_update(self, walls, grid):
        if not self.memory_pos:
            self.state = "patrol"
            return
        if not self.path or self.path_index >= len(self.path):
            self.compute_path_to(self.memory_pos, grid)
        if self.path and self.path_index < len(self.path):
            self.follow_path(walls, grid)
        else:
            self.direct_move_toward(self.memory_pos, walls)
        self.memory_timer -= 1
        if self.has_reached_target(self.memory_pos) or self.memory_timer <= 0:
            self.state = "search"
            self.search_timer = GUARD_SEARCH_DURATION // 2
            self.memory_pos = None

    def patrol_move(self, walls, grid):
        """巡逻时先探索地图获取全局信息，再按路线巡逻"""
        # ---- 初始探索阶段：游戏开始后先走遍地图 ----
        if self._exploration_phase:
            self._exploration_frames -= 1
            if self._exploration_frames <= 0:
                self._exploration_phase = False
                self._exploration_waypoints = []
                self.path = []
                self.path_index = 0

            if not self._exploration_waypoints or not self.path or self.path_index >= len(self.path):
                self._exploration_waypoints = self._generate_exploration_waypoints()
                if self._exploration_waypoints:
                    next_wp = self._exploration_waypoints.pop(0)
                    self.compute_path_to(next_wp, grid)
                else:
                    self._exploration_phase = False  # 无路可走，结束探索
                    self.path = []
                    self.path_index = 0

            if self.path and self.path_index < len(self.path):
                self.follow_path(walls, grid)
            else:
                if self._exploration_waypoints and self.path_index >= len(self.path):
                    if not self.path or self.path_index >= len(self.path):
                        self.compute_path_to(self._exploration_waypoints[0], grid)
            return

        # ---- 守卫停滞检测：10 帧不动则强制切目标 ----
        cur_cell = self.get_grid_cell(self.rect.center, grid) if grid else None
        if cur_cell and cur_cell == self._guard_last_cell:
            self._guard_stayed_frames += 1
        else:
            self._guard_stayed_frames = 0
            self._guard_last_cell = cur_cell
        if self._guard_stayed_frames > 10:
            self._guard_stayed_frames = 0
            self.idle_target = None
            self.path = []
            self.path_index = 0
            # 强制向随机方向冲刺几步
            ang = random.uniform(0, 2 * math.pi)
            self.move_with_collisions(math.cos(ang) * self.speed * 5,
                                      math.sin(ang) * self.speed * 5, walls)

        # ---- 正常巡逻：绕圈循环 ----
        if not hasattr(self, '_patrol_cycle_idx'):
            self._patrol_cycle_idx = 0
        if self.patrol_points and len(self.patrol_points) > 1:
            # 循环遍历巡逻点
            target_pt = self.patrol_points[self._patrol_cycle_idx]
            if self.has_reached_target(target_pt, threshold=30):
                self._patrol_cycle_idx = (self._patrol_cycle_idx + 1) % len(self.patrol_points)
                target_pt = self.patrol_points[self._patrol_cycle_idx]
            if not self.path or self.path_index >= len(self.path):
                self.compute_path_to(target_pt, grid)
            if self.path and self.path_index < len(self.path):
                self.follow_path(walls, grid)
            else:
                self.direct_move_toward(target_pt, walls)
        else:
            # 无巡逻点：随机走动
            self.idle_timer -= 1
            if self.idle_timer <= 0:
                self.idle_target = self.choose_random_patrol_target()
                self.compute_path_to(self.idle_target, grid)
                self.idle_timer = random.randint(GUARD_IDLE_SWITCH // 3, GUARD_IDLE_SWITCH // 2)
            if self.path and self.path_index < len(self.path):
                self.follow_path(walls, grid)
            else:
                if self.idle_target:
                    self.direct_move_toward(self.idle_target, walls)

    def _generate_exploration_waypoints(self):
        """生成探索路径点：覆盖地图四角、四边、中央及过渡区域"""
        m = 40  # 边缘留白
        waypoints = [
            # 四角（更贴近边缘）
            (m, m), (SCREEN_WIDTH - m, m),
            (SCREEN_WIDTH - m, SCREEN_HEIGHT - m),
            (m, SCREEN_HEIGHT - m),
            # 四边中点
            (SCREEN_WIDTH // 2, m),
            (SCREEN_WIDTH // 2, SCREEN_HEIGHT - m),
            (m, SCREEN_HEIGHT // 2),
            (SCREEN_WIDTH - m, SCREEN_HEIGHT // 2),
            # 内部十字
            (SCREEN_WIDTH // 2, SCREEN_HEIGHT // 4),
            (SCREEN_WIDTH // 2, SCREEN_HEIGHT * 3 // 4),
            (SCREEN_WIDTH // 4, SCREEN_HEIGHT // 2),
            (SCREEN_WIDTH * 3 // 4, SCREEN_HEIGHT // 2),
            # 四个象限过渡点
            (SCREEN_WIDTH // 4, SCREEN_HEIGHT // 4),
            (SCREEN_WIDTH * 3 // 4, SCREEN_HEIGHT // 4),
            (SCREEN_WIDTH // 4, SCREEN_HEIGHT * 3 // 4),
            (SCREEN_WIDTH * 3 // 4, SCREEN_HEIGHT * 3 // 4),
        ]
        random.shuffle(waypoints)
        return waypoints

    def choose_random_patrol_target(self):
        # 75% 概率选随机地图位置（更靠近边缘），25% 选预设巡逻点
        if random.random() < 0.75:
            margin = 35
            return (random.randint(margin, SCREEN_WIDTH - margin),
                    random.randint(margin, SCREEN_HEIGHT - margin))
        if self.patrol_points:
            return random.choice(self.patrol_points)
        return (self.rect.centerx, self.rect.centery)

    def chase_move(self, target, walls, grid):
        # ★ 优先直接追逐：每帧朝玩家当前位置移动（流畅且实时响应）
        # 高级守卫加入预测
        if self.level >= 2:
            predict_frames = 12 if self.level == 2 else 18
            target_x = target.rect.centerx + target.vx * predict_frames
            target_y = target.rect.centery + target.vy * predict_frames
        else:
            target_x = target.rect.centerx
            target_y = target.rect.centery
        target_x = max(0, min(SCREEN_WIDTH, target_x))
        target_y = max(0, min(SCREEN_HEIGHT, target_y))
        dx = target_x - self.rect.centerx
        dy = target_y - self.rect.centery
        dist = math.hypot(dx, dy)
        if dist == 0:
            return
        move_x = (dx / dist) * self.speed
        move_y = (dy / dist) * self.speed
        old_center = self.rect.center
        self.move_with_collisions(move_x, move_y, walls)
        moved = math.hypot(self.rect.centerx - old_center[0],
                           self.rect.centery - old_center[1])
        self.last_dx = move_x
        self.last_dy = move_y
        # 直接移动被障碍物卡住
        if moved < 1 and dist > 10:
            # 尝试沿墙面滑行
            if abs(dx) > abs(dy):
                self.move_with_collisions(0, self.speed if dy >= 0 else -self.speed, walls)
            else:
                self.move_with_collisions(self.speed if dx >= 0 else -self.speed, 0, walls)
            # 滑行后还是卡住 → A*绕路
            new_center = self.rect.center
            slid = math.hypot(new_center[0] - old_center[0], new_center[1] - old_center[1])
            if slid < 1:
                if not self.path or self.path_index >= len(self.path):
                    self.compute_path_to((target_x, target_y), grid)
                if self.path and self.path_index < len(self.path):
                    self.follow_path(walls, grid)

    def direct_move_toward(self, target_pos, walls):
        target_x, target_y = target_pos
        dx = target_x - self.rect.centerx
        dy = target_y - self.rect.centery
        dist = math.hypot(dx, dy)
        if dist == 0:
            return
        move_x = (dx / dist) * self.speed
        move_y = (dy / dist) * self.speed
        old_center = self.rect.center
        self.move_with_collisions(move_x, move_y, walls)
        moved = math.hypot(self.rect.centerx - old_center[0], self.rect.centery - old_center[1])
        if moved < 1 and dist > 10:
            if abs(dx) > abs(dy):
                self.move_with_collisions(0, self.speed if dy >= 0 else -self.speed, walls)
            else:
                self.move_with_collisions(self.speed if dx >= 0 else -self.speed, 0, walls)
        if moved >= 1:
            self.last_dx = move_x
            self.last_dy = move_y

    def has_reached_target(self, target_pos, threshold=6):
        if not target_pos:
            return False
        dx = target_pos[0] - self.rect.centerx
        dy = target_pos[1] - self.rect.centery
        return math.hypot(dx, dy) <= threshold

    def search_move(self, walls, grid):
        if not self.search_center:
            return
        if self.search_phase == 0:
            if not self.path or self.path_index >= len(self.path):
                self.compute_path_to(self.search_center, grid)
            if self.path and self.path_index < len(self.path):
                self.follow_path(walls, grid)
            else:
                self.direct_move_toward(self.search_center, walls)
            if self.has_reached_target(self.search_center):
                self.search_phase = 1
                self.search_spin_angle = 0
        else:
            self.search_spin_angle = (self.search_spin_angle + SPIN_ROTATION_SPEED * 1.5) % 360
            rad = math.radians(self.search_spin_angle)
            self.last_dx = math.cos(rad)
            self.last_dy = math.sin(rad)
            radius = 30 + (GUARD_SEARCH_DURATION - self.search_timer) * 0.8
            circle_x = self.search_center[0] + radius * math.cos(rad)
            circle_y = self.search_center[1] + radius * math.sin(rad)
            target = (max(0, min(SCREEN_WIDTH, circle_x)), max(0, min(SCREEN_HEIGHT, circle_y)))
            if not self.path or self.path_index >= len(self.path):
                self.compute_path_to(target, grid)
            if self.path and self.path_index < len(self.path):
                self.follow_path(walls, grid)
            else:
                self.direct_move_toward(target, walls)

    # ---------- 感知 ----------
    def can_see_player(self, target):
        dx = target.rect.centerx - self.rect.centerx
        dy = target.rect.centery - self.rect.centery
        distance = math.hypot(dx, dy)
        if self.state in ("search", "chase", "move_to_memory"):
            view_dist = GUARD_VIEW_DISTANCE * 1.3
            view_angle = GUARD_VIEW_ANGLE * 1.5
        else:
            view_dist = GUARD_VIEW_DISTANCE
            view_angle = GUARD_VIEW_ANGLE
        if distance > view_dist:
            return False
        if self.vision_shape == "圆形":
            return True
        if self.last_dx == 0 and self.last_dy == 0:
            direction_angle = 0
        else:
            direction_angle = math.degrees(math.atan2(self.last_dy, self.last_dx))
        angle_to_player = math.degrees(math.atan2(dy, dx))
        angle_diff = abs(angle_to_player - direction_angle)
        angle_diff = min(angle_diff, 360 - angle_diff)
        return angle_diff < view_angle / 2

    def can_hear_player(self, target):
        if target.vx == 0 and target.vy == 0:
            return False
        dx = target.rect.centerx - self.rect.centerx
        dy = target.rect.centery - self.rect.centery
        return math.hypot(dx, dy) <= GUARD_SOUND_RANGE

    # ---------- 移动与碰撞 ----------
    def move_with_collisions(self, move_x, move_y, walls):
        self.rect.x += move_x
        for wall in walls:
            if self.rect.colliderect(wall):
                if move_x > 0:
                    self.rect.right = wall.left
                elif move_x < 0:
                    self.rect.left = wall.right
        self.rect.y += move_y
        for wall in walls:
            if self.rect.colliderect(wall):
                if move_y > 0:
                    self.rect.bottom = wall.top
                elif move_y < 0:
                    self.rect.top = wall.bottom
        self.rect.clamp_ip(pygame.Rect(0, 0, SCREEN_WIDTH, SCREEN_HEIGHT))

    # ---------- 路径规划 ----------
    def get_grid_cell(self, pos, grid):
        cols = len(grid[0])
        rows = len(grid)
        col = int(pos[0] // GRID_CELL_SIZE)
        row = int(pos[1] // GRID_CELL_SIZE)
        col = max(0, min(cols - 1, col))
        row = max(0, min(rows - 1, row))
        return col, row

    def compute_path_to(self, target_pos, grid):
        """A* 寻路（带冷却：巡逻冷却3帧，追逐不冷却）"""
        cooldown = 0 if self.state == "chase" else 3
        self._path_cooldown = max(0, self._path_cooldown - 1)
        if self._path_cooldown > 0 and self.path:
            return
        if grid is None:
            self.path = []
            self.path_index = 0
            return
        start = self.get_grid_cell(self.rect.center, grid)
        goal = self.get_grid_cell(target_pos, grid)
        if grid[goal[1]][goal[0]] != 0:
            goal = self.find_nearest_passable(goal, grid)
        self.path = self.find_path(start, goal, grid)
        self.path_index = 0
        self._path_cooldown = cooldown

    def find_nearest_passable(self, pos, grid):
        cols = len(grid[0])
        rows = len(grid)
        q = deque([pos])
        visited = {pos}
        while q:
            cur = q.popleft()
            if 0 <= cur[0] < cols and 0 <= cur[1] < rows and grid[cur[1]][cur[0]] == 0:
                return cur
            for dx, dy in [(1, 0), (-1, 0), (0, 1), (0, -1)]:
                nx, ny = cur[0] + dx, cur[1] + dy
                if 0 <= nx < cols and 0 <= ny < rows and (nx, ny) not in visited:
                    visited.add((nx, ny))
                    q.append((nx, ny))
        return pos

    def follow_path(self, walls, grid):
        if not self.path or self.path_index >= len(self.path):
            self._wall_bump_frames = 0
            return
        if self._is_stuck():
            self._force_unstuck(walls)
            return
        target_cell = self.path[self.path_index]
        target_x = target_cell[0] * GRID_CELL_SIZE + GRID_CELL_SIZE // 2
        target_y = target_cell[1] * GRID_CELL_SIZE + GRID_CELL_SIZE // 2
        dx = target_x - self.rect.centerx
        dy = target_y - self.rect.centery
        dist = math.hypot(dx, dy)
        if dist == 0:
            self.path_index += 1
            return
        move_x = (dx / dist) * self.speed
        move_y = (dy / dist) * self.speed
        if dist <= self.speed + 4:
            self.rect.center = (target_x, target_y)
            self.path_index += 1
            self._wall_bump_frames = 0
        else:
            old = self.rect.center
            self.move_with_collisions(move_x, move_y, walls)
            moved = math.hypot(self.rect.centerx - old[0], self.rect.centery - old[1])
            self.last_dx = move_x
            self.last_dy = move_y
            if moved < 0.5:
                self._wall_bump_frames += 1
                # 撞墙超过 8 帧 → 强制跳过当前节点+随机偏转方向
                if self._wall_bump_frames > 8:
                    self.path_index += 1
                    self._wall_bump_frames = 0
                    # 沿墙面滑行
                    if abs(dx) > abs(dy):
                        self.move_with_collisions(0, self.speed if dy >= 0 else -self.speed, walls)
                    else:
                        self.move_with_collisions(self.speed if dx >= 0 else -self.speed, 0, walls)
            else:
                self._wall_bump_frames = 0
                # 移动了但没到达路径点 → 不下个帧继续朝同一路径点前进

    def find_path(self, start, goal, grid):
        if start == goal:
            return [goal]
        cols = len(grid[0])
        rows = len(grid)

        def heuristic(a, b):
            return abs(a[0] - b[0]) + abs(a[1] - b[1])

        open_set = []
        heapq.heappush(open_set, (heuristic(start, goal), 0, start))
        came_from = {start: None}
        g_score = {start: 0}
        iterations = 0

        while open_set and iterations < A_STAR_MAX_ITERATIONS:
            iterations += 1
            _, current_cost, current = heapq.heappop(open_set)
            if current == goal:
                break
            for dx, dy in [(1, 0), (-1, 0), (0, 1), (0, -1)]:
                neighbor = (current[0] + dx, current[1] + dy)
                if not (0 <= neighbor[0] < cols and 0 <= neighbor[1] < rows):
                    continue
                if grid[neighbor[1]][neighbor[0]] != 0:
                    continue
                tentative = current_cost + 1
                if tentative < g_score.get(neighbor, float('inf')):
                    g_score[neighbor] = tentative
                    priority = tentative + heuristic(neighbor, goal)
                    heapq.heappush(open_set, (priority, tentative, neighbor))
                    came_from[neighbor] = current
        if goal not in came_from:
            return []
        path = []
        node = goal
        while node is not None:
            path.append(node)
            node = came_from[node]
        return list(reversed(path))

    # ---------- 绘制 ----------
    def draw(self, screen):
        state_color = BLUE
        if self.state == "chase":
            state_color = RED
        elif self.state == "hear":
            state_color = YELLOW
        elif self.state == "search":
            state_color = ORANGE
        elif self.state == "move_to_memory":
            state_color = (200, 100, 255)

        pygame.draw.rect(screen, state_color, self.rect, border_radius=6)
        pygame.draw.rect(screen, BLACK, self.rect, 2, border_radius=6)

        eye_y = self.rect.centery - 4
        left_eye = (self.rect.centerx - 6, eye_y)
        right_eye = (self.rect.centerx + 6, eye_y)
        pygame.draw.circle(screen, WHITE, left_eye, 3)
        pygame.draw.circle(screen, WHITE, right_eye, 3)
        pygame.draw.circle(screen, BLACK, left_eye, 1)
        pygame.draw.circle(screen, BLACK, right_eye, 1)

        if self.state == "chase":
            pygame.draw.circle(screen, ORANGE, self.rect.center, self.rect.width, 2)
        elif self.state == "hear":
            pygame.draw.circle(screen, YELLOW, self.rect.center, self.rect.width, 2)
        elif self.state == "search":
            pygame.draw.circle(screen, (180, 100, 240), self.rect.center, self.rect.width + 4, 2)
        elif self.state == "move_to_memory":
            pygame.draw.circle(screen, (200, 100, 255), self.rect.center, self.rect.width + 6, 2)

        font = get_chinese_font(20)
        role_label = "拦截" if self.role == "intercept" else "追击"
        state_labels = {
            "patrol": ("巡逻", WHITE),
            "hear": ("听声", BLACK),
            "chase": ("追逐!", WHITE),
            "search": ("搜索", BLACK),
            "move_to_memory": ("记忆", WHITE),
        }
        label, label_color = state_labels.get(self.state, ("巡逻", WHITE))
        text = font.render(f"[{role_label} L{self.level}] {label}", True, label_color)
        screen.blit(text, (self.rect.x, self.rect.y - 20))

        self.draw_vision_cone(screen)
        # 绘制寻路路径（若开启）
        if Guard.show_path and self.path and len(self.path) > 0:
            pts = []
            for cell in self.path:
                cx = cell[0] * GRID_CELL_SIZE + GRID_CELL_SIZE // 2
                cy = cell[1] * GRID_CELL_SIZE + GRID_CELL_SIZE // 2
                pts.append((cx, cy))
            if len(pts) > 1:
                pygame.draw.lines(screen, (20, 20, 20), False, pts, 5)
                pygame.draw.lines(screen, (0, 200, 180), False, pts, 2)
            else:
                for pt in pts:
                    pygame.draw.circle(screen, (20, 20, 20), pt, 6)
                    pygame.draw.circle(screen, (0, 200, 180), pt, 4)

    def draw_vision_cone(self, screen):
        if self.last_dx == 0 and self.last_dy == 0:
            return

        if self.state in ("search", "chase", "move_to_memory"):
            radius = GUARD_VIEW_DISTANCE * 1.3
            view_angle = GUARD_VIEW_ANGLE * 1.5
        else:
            radius = GUARD_VIEW_DISTANCE
            view_angle = GUARD_VIEW_ANGLE

        vision_surface = pygame.Surface((SCREEN_WIDTH, SCREEN_HEIGHT), pygame.SRCALPHA)

        if self.vision_shape == "圆形":
            pygame.draw.circle(vision_surface, (255, 0, 0, 40), self.rect.center, int(radius))
            pygame.draw.circle(vision_surface, (255, 0, 0), self.rect.center, int(radius), 1)
        else:
            direction_angle = math.degrees(math.atan2(self.last_dy, self.last_dx))
            start_angle = math.radians(direction_angle - view_angle / 2)
            end_angle = math.radians(direction_angle + view_angle / 2)
            points = [self.rect.center]
            angle = start_angle
            while angle <= end_angle:
                x = self.rect.centerx + radius * math.cos(angle)
                y = self.rect.centery + radius * math.sin(angle)
                points.append((x, y))
                angle += math.radians(5)
            if len(points) > 2:
                pygame.draw.polygon(vision_surface, (255, 0, 0, 60), points)
                pygame.draw.polygon(vision_surface, (255, 0, 0), points, 1)

        screen.blit(vision_surface, (0, 0))