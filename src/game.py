import pygame
import sys
import math
import random
from collections import deque
from settings import *
from player import Player
from guard import Guard
from ai_runner import AIRunner

class Game:
    def __init__(self, seed=None):
        pygame.init()
        self.screen = pygame.display.set_mode((SCREEN_WIDTH, SCREEN_HEIGHT))
        pygame.display.set_caption("守卫与窃贼 - 游戏AI作业")
        self.clock = pygame.time.Clock()
        self.running = True
        self.font = get_chinese_font(36)
        self.small_font = get_chinese_font(24)
        self.restart_button_rect = pygame.Rect(SCREEN_WIDTH // 2 - 90, SCREEN_HEIGHT // 2 + 60, 180, 40)
        self.seed = seed if seed is not None else 42
        self.seed_locked = seed is not None
        self.seed_edit_buf = ""    # 种子手动输入缓冲区
        self.map_state = None
        self.started = False

        # ----- 开始界面选项 -----
        # 操作模式：操控囚徒(逃逸) / 操控监管者(追捕) / 都不操控(AI观看)
        self.play_mode_idx = 0
        self.play_mode_choices = ["操控囚徒", "操控监管者", "都不操控"]
        self._apply_play_mode()   # 初始化 game_type 和 is_ai_watch

        # 可见模式：visible / dark
        self.mode_choices = ["visible", "dark"]
        self.mode_index = 0
        self.mode = self.mode_choices[self.mode_index]

        # 守卫等级 1-3
        self.level_choices = [1, 2, 3]
        self.level_index = 0
        self.level = self.level_choices[self.level_index]

        # AI 守卫总数量
        self.ai_guard_count = 3
        self.ai_guard_min = 1
        self.ai_guard_max = 5

        # 逃跑 AI 难度（仅 chase 模式）
        self.runner_diff_idx = 1
        self.runner_diff_choices = ["easy", "medium", "hard"]

        # 逃跑 AI 视野
        self.runner_vision_idx = 0
        self.runner_vision_choices = ["full", "limited"]

        # 逃跑 AI 策略
        self.runner_strategy_idx = 0
        self.runner_strategy_choices = ["known", "explore"]

        # 囚徒是否需要钥匙（仅 chase 模式）
        self.runner_key_req_idx = 1
        self.runner_key_req_choices = ["需要", "不需要"]

        # 监管者视野形状
        self.guard_vision_shape_idx = 0
        self.guard_vision_shape_choices = ["扇形", "圆形"]

        # 囚徒视野形状（仅 chase 模式）
        self.runner_vision_shape_idx = 0
        self.runner_vision_shape_choices = ["扇形", "圆形"]

        # 囚徒路径可视化级别（0=不显示,1=线,2=点）
        self.runner_path_level_idx = 0
        self.runner_path_level_choices = ["不显示", "路径线", "路径点"]

        # 囚徒 AI 类型：规则AI 或 RL强化学习
        self.prisoner_ai_idx = 0
        self.prisoner_ai_choices = ["规则AI", "RL强化学习"]

        # AI 路径显示选项（初始界面选择）：0=不显示,1=囚徒,2=监管者,3=全部
        self.ai_path_display_idx = 0
        self.ai_path_display_choices = ["不显示", "囚徒", "监管者", "全部"]

        # 守卫智能拦截数量
        self.guard_intercept_count = 0
        self.guard_intercept_max = 5

        # 当前编辑的选项组
        self.focus_group = 0

        self.reset_game()
        self.show_ai_panel = True   # 显示行为面板
        self.show_runner_path = False  # 显示囚徒路径
    # ============ 事件处理 ============
    def handle_events(self):
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                self.running = False
            if not self.started:
                self.handle_start_events(event)
            # 游戏内按 P 切换囚徒路径可视化
            if event.type == pygame.KEYDOWN and event.key == pygame.K_p:
                self.show_runner_path = not self.show_runner_path
                AIRunner.show_path = self.show_runner_path
            if self.game_over:
                if event.type == pygame.KEYDOWN and event.key == pygame.K_r:
                    self.reset_game(keep_map=True, start=True)
                if event.type == pygame.MOUSEBUTTONDOWN and event.button == 1:
                    if self.restart_button_rect.collidepoint(event.pos):
                        self.reset_game(keep_map=True, start=True)

    def handle_start_events(self, event):
        if event.type == pygame.KEYDOWN:
            k = event.key
            seed_focus = 13 if self.game_type == "chase" else 6
    def _get_guard_role(self, index):
        """根据守卫索引返回角色：前 guard_intercept_count 个为 intercept，其余 chase"""
        return "intercept" if index < self.guard_intercept_count else "chase"

    def _get_seed_focus(self):
        return 14 if self.game_type == "chase" else 7

    def _get_max_focus(self):
        return 14 if self.game_type == "chase" else 7

    def handle_start_events(self, event):
        if event.type == pygame.KEYDOWN:
            k = event.key
            seed_focus = self._get_seed_focus()
            if self.focus_group == seed_focus and not self.seed_locked:
                if pygame.K_0 <= k <= pygame.K_9:
                    self.seed_edit_buf += chr(k)
                    if len(self.seed_edit_buf) > 5:
                        self.seed_edit_buf = self.seed_edit_buf[:5]
                elif k == pygame.K_BACKSPACE:
                    self.seed_edit_buf = self.seed_edit_buf[:-1]
                elif k == pygame.K_RETURN or k == pygame.K_KP_ENTER:
                    if self.seed_edit_buf:
                        self.seed = int(self.seed_edit_buf) % 10000
                    self.seed_edit_buf = ""
                    # Enter 确认种子并开始游戏
                    self.start_game()
                # 种子编辑模式下不处理其他键（包括 W/S 导航）
                return

            # 切换焦点组（W/S）
            if k in (pygame.K_w, pygame.K_UP):
                self.focus_group = max(0, self.focus_group - 1)
            elif k in (pygame.K_s, pygame.K_DOWN):
                max_focus = self._get_max_focus()
                self.focus_group = min(max_focus, self.focus_group + 1)
            # 调整选项（A/D 或 ←/→）
            elif k in (pygame.K_a, pygame.K_LEFT):
                self.adjust_option(-1)
            elif k in (pygame.K_d, pygame.K_RIGHT):
                self.adjust_option(1)
            elif k in (pygame.K_RETURN, pygame.K_SPACE):
                self.start_game()

    def _apply_play_mode(self):
        """从 play_mode_idx 派生 game_type 和 is_ai_watch"""
        mode = self.play_mode_choices[self.play_mode_idx]
        if mode == "操控囚徒":
            self.game_type = "escape"
            self.is_ai_watch = False
        elif mode == "操控监管者":
            self.game_type = "chase"
            self.is_ai_watch = False
        else:  # 都不操控
            self.game_type = "chase"
            self.is_ai_watch = True

    def adjust_option(self, direction):
        g = self.focus_group
        if g == 0:
            self.play_mode_idx = max(0, min(2, self.play_mode_idx + direction))
            self._apply_play_mode()
        elif g == 1:
            self.mode_index = max(0, min(1, self.mode_index + direction))
            self.mode = self.mode_choices[self.mode_index]
        elif g == 2:
            self.level_index = max(0, min(2, self.level_index + direction))
            self.level = self.level_choices[self.level_index]
        elif g == 3:
            self.ai_guard_count = max(self.ai_guard_min, min(self.ai_guard_max, self.ai_guard_count + direction))
        elif g == 4 and self.game_type == "chase":
            self.runner_diff_idx = max(0, min(2, self.runner_diff_idx + direction))
        elif g == 5 and self.game_type == "chase":
            self.runner_vision_idx = max(0, min(1, self.runner_vision_idx + direction))
        elif g == 6 and self.game_type == "chase":
            self.runner_strategy_idx = max(0, min(1, self.runner_strategy_idx + direction))
        elif g == 7 and self.game_type == "chase":
            self.runner_key_req_idx = max(0, min(1, self.runner_key_req_idx + direction))
        elif g == 8 and self.game_type == "chase":
            self.guard_vision_shape_idx = max(0, min(1, self.guard_vision_shape_idx + direction))
        elif g == 9 and self.game_type == "chase":
            self.runner_vision_shape_idx = max(0, min(1, self.runner_vision_shape_idx + direction))
        elif g == 10 and self.game_type == "chase":
            self.runner_path_level_idx = max(0, min(2, self.runner_path_level_idx + direction))
            try:
                AIRunner.path_draw_level = self.runner_path_level_idx
            except Exception:
                pass
        elif (g == 11 and self.game_type == "chase") or (g == 4 and self.game_type != "chase"):
            self.ai_path_display_idx = max(0, min(3, self.ai_path_display_idx + direction))
            try:
                if self.ai_path_display_idx in (1, 3):
                    AIRunner.path_draw_level = max(1, AIRunner.path_draw_level)
                else:
                    AIRunner.path_draw_level = 0
            except Exception:
                pass
        elif (g == 12 and self.game_type == "chase") or (g == 5 and self.game_type != "chase"):
            self.prisoner_ai_idx = max(0, min(1, self.prisoner_ai_idx + direction))
        elif (g == 13 and self.game_type == "chase") or (g == 6 and self.game_type != "chase"):
            self.guard_intercept_count = max(0, min(self.ai_guard_count, self.guard_intercept_count + direction))
        max_focus = self._get_max_focus()
        self.focus_group = max(0, min(max_focus, self.focus_group))
    def start_game(self):
        self._apply_play_mode()
        self.mode = self.mode_choices[self.mode_index]
        self.level = self.level_choices[self.level_index]
        # 应用路径可视化设置
        try:
            if self.ai_path_display_idx in (1, 3):
                AIRunner.path_draw_level = max(1, self.runner_path_level_idx) if self.runner_path_level_idx > 0 else 1
            else:
                AIRunner.path_draw_level = self.runner_path_level_idx
        except Exception:
            pass
        try:
            from guard import Guard
            Guard.show_path = self.ai_path_display_idx in (2, 3)
        except Exception:
            pass
        self.reset_game(start=True)

    # ============ 重置 ============
    def reset_game(self, keep_map=False, start=False):
        guard_vision = self.guard_vision_shape_choices[self.guard_vision_shape_idx]
        runner_vision_shape = self.runner_vision_shape_choices[self.runner_vision_shape_idx]
        # 钥匙需求配置
        runner_key_req = self.runner_key_req_choices[self.runner_key_req_idx] == "需要"

        self.player = None
        self.player_guards = []
        self.guards = []
        self.ai_runner = None
        self.has_key = False
        self.game_over = False
        self.win = False
        self.result = ""
        self.started = start

        # 第一步：确保地图数据就绪（门位置必须正确）
        if keep_map and self.map_state:
            self.door_rect = self.map_state["door_rect"].copy()
            self.door2_rect = self.map_state["door2_rect"].copy()
            self.door_rects = [self.door_rect, self.door2_rect]
            self.wall_rects = [rect.copy() for rect in self.map_state["wall_rects"]]
            self.key_rect = None
            if self.map_state.get("key_rect"):
                self.key_rect = self.map_state["key_rect"].copy()
            self.grid = [row[:] for row in self.map_state["grid"]]
            # 保留地图时仍需重新创建角色
            self._create_characters(guard_vision, runner_vision_shape, runner_key_req)
        else:
            if self.seed is not None:
                random.seed(self.seed)
            # 先创建角色（获得 rect 位置），再生成地图时避开角色出生点
            self._create_characters(guard_vision, runner_vision_shape, runner_key_req)
            self.generate_map()

        # ★ 玩家囚徒模式：强制无钥匙，去掉钥匙
        if self.game_type == "escape" and self.player and not self.is_ai_watch:
            self.key_rect = None
            self.has_key = True  # 门直接可开

        # 应用囚徒路径可视化初始设置
        try:
            AIRunner.path_draw_level = self.runner_path_level_idx
        except Exception:
            pass
        # 应用 AI 路径显示初始设置（囚徒/监管者/全部）
        try:
            if self.ai_path_display_idx in (1, 3):
                AIRunner.path_draw_level = max(1, AIRunner.path_draw_level)
            else:
                AIRunner.path_draw_level = 0
        except Exception:
            pass
        try:
            from guard import Guard
            Guard.show_path = self.ai_path_display_idx in (2, 3)
        except Exception:
            pass

        # 第二步：创建角色（现在在 generate_map 之前调用，确保角色位置被避开）
        self._create_characters(guard_vision, runner_vision_shape, runner_key_req)

    def _create_characters(self, guard_vision, runner_vision_shape, runner_key_req):
        """创建所有角色——在 generate_map 之前调用以记录出生位置"""
        if self.game_type == "chase":
            self.player = None
            chase_guard_pos = [
                # 守卫0：纵向覆盖左半区
                (400, 100, [(400, 100), (400, 350), (400, 600)]),
                # 守卫1：纵向覆盖右半区
                (600, 100, [(600, 100), (600, 350), (600, 600)]),
                # 守卫2：覆盖左上至左中
                (100, 80, [(80, 80), (250, 80), (250, 300), (100, 350)]),
                # 守卫3：覆盖底部横向
                (300, 600, [(300, 600), (600, 600), (900, 600), (600, 500)]),
                # 守卫4：覆盖顶部横向
                (300, 80, [(300, 80), (600, 80), (900, 80), (600, 180)])
            ]
            self.player_guards = []
            self.guards = []
            total_guards = min(self.ai_guard_count, len(chase_guard_pos))
            for i in range(total_guards):
                x, y, patrol = chase_guard_pos[i]
                if self.is_ai_watch:
                    role = self._get_guard_role(i)
                    g = Guard(x, y, patrol, level=self.level, vision_shape=guard_vision,
                              chase_speeds=GUARD_CHASE_SPEEDS, role=role)
                    g.color = (200, 100 + i * 30, 80)
                    self.guards.append(g)
                else:
                    if i < 2:
                        ctrl = "arrows" if i == 0 else "wasd"
                        pg = Player(x, y, control=ctrl, speed=PLAYER_GUARD_SPEED)
                        pg.color = (255, 150, 0) if i == 0 else (255, 200, 0)
                        pg.rect = pygame.Rect(x, y, GUARD_SIZE, GUARD_SIZE)
                        self.player_guards.append(pg)
                    else:
                        role = self._get_guard_role(i - 2)  # AI守卫从索引0开始计数
                        g = Guard(x, y, patrol, level=self.level, vision_shape=guard_vision,
                                  chase_speeds=GUARD_CHASE_SPEEDS, role=role)
                        self.guards.append(g)
            runner_start = (500, 30)
            if self.prisoner_ai_choices[self.prisoner_ai_idx] == "RL强化学习":
                from ai_runner import RLRunner
                import os
                model_path = os.path.join(os.path.dirname(__file__), "runner_enhanced.zip")
                self.ai_runner = RLRunner(
                    runner_start[0], runner_start[1],
                    self.door_rects,
                    model_path=model_path,
                    key_required=runner_key_req,
                    key_pos=self.key_rect.center if self.key_rect else None
                )
            else:
                diff = self.runner_diff_choices[self.runner_diff_idx]
                vis = self.runner_vision_choices[self.runner_vision_idx]
                strat = self.runner_strategy_choices[self.runner_strategy_idx]
                self.ai_runner = AIRunner(
                    runner_start[0], runner_start[1],
                    self.door_rects,
                    difficulty=diff, vision=vis, strategy=strat,
                    vision_shape=runner_vision_shape,
                    key_required=runner_key_req,
                    key_pos=self.key_rect.center if self.key_rect else None
                )
        else:
            if not self.is_ai_watch:
                self.player = Player(*PLAYER_START_POS, control="both", speed=PLAYER_SPEED)
            else:
                runner_start = PLAYER_START_POS
                diff = self.runner_diff_choices[self.runner_diff_idx]
                vis = self.runner_vision_choices[self.runner_vision_idx]
                strat = self.runner_strategy_choices[self.runner_strategy_idx]
                self.ai_runner = AIRunner(
                    runner_start[0], runner_start[1],
                    self.door_rects,
                    difficulty=diff, vision=vis, strategy=strat,
                    vision_shape=runner_vision_shape,
                    key_required=runner_key_req,
                    key_pos=self.key_rect.center if self.key_rect else None
                )
            guard_positions = [
                # 守卫0：左侧纵向
                (150, 100, [(100, 100), (150, 100), (150, 300), (100, 350)]),
                # 守卫1：顶部横向
                (300, 60, [(300, 60), (520, 60), (750, 60)]),
                # 守卫2：右侧纵向
                (720, 150, [(720, 120), (720, 300), (720, 480)]),
                # 守卫3：底部左侧横向
                (120, 560, [(120, 560), (300, 540), (500, 540)]),
                # 守卫4：底部右侧横向
                (650, 560, [(650, 560), (820, 420), (950, 420)])
            ]
            total = self.ai_guard_count
            for idx, (x, y, patrol) in enumerate(guard_positions[:total]):
                if math.hypot(x - PLAYER_START_POS[0], y - PLAYER_START_POS[1]) < MIN_GUARD_DISTANCE:
                    x = PLAYER_START_POS[0] + MIN_GUARD_DISTANCE
                role = self._get_guard_role(idx)
                self.guards.append(Guard(x, y, patrol, level=self.level, vision_shape=guard_vision,
                                         chase_speeds=ESCAPE_GUARD_CHASE_SPEEDS, role=role))

    def generate_map(self):
        if self.game_type == "chase":
            # 追捕模式：门在左右两端(中间是大片空地)
            self.door_rect = pygame.Rect(10, 300, DOOR_WIDTH, DOOR_HEIGHT)       # 左门
            self.door2_rect = pygame.Rect(SCREEN_WIDTH - DOOR_WIDTH - 10, 300, DOOR_WIDTH, DOOR_HEIGHT)  # 右门
            self.door_rects = [self.door_rect, self.door2_rect]
            all_rects = [self.door_rect, self.door2_rect]
            for g in self.guards:
                all_rects.append(g.rect)
            for pg in self.player_guards:
                all_rects.append(pg.rect)
            if self.ai_runner:
                all_rects.append(self.ai_runner.rect)
            # Chase 模式障碍物少一半，让地图更开阔
            self.wall_rects = self.generate_obstacles(all_rects, max_obs=OBSTACLE_COUNT // 2)
        else:
            # 逃逸模式：门在右下角和右上角
            self.door_rect = pygame.Rect(SCREEN_WIDTH - 100, SCREEN_HEIGHT - 90, DOOR_WIDTH, DOOR_HEIGHT)
            self.door2_rect = pygame.Rect(SCREEN_WIDTH - 100, 60, DOOR_WIDTH, DOOR_HEIGHT)
            self.door_rects = [self.door_rect, self.door2_rect]
            all_rects = [self.door_rect, self.door2_rect]
            if self.player:
                all_rects.append(self.player.rect)
            for g in self.guards:
                all_rects.append(g.rect)
            for pg in self.player_guards:
                all_rects.append(pg.rect)
            if self.ai_runner:
                all_rects.append(self.ai_runner.rect)
            self.wall_rects = self.generate_obstacles(all_rects)
        self.original_key_rect = self.place_key(all_rects, self.wall_rects)
        self.key_rect = self.original_key_rect.copy() if self.original_key_rect else None
        self.grid = self.build_grid(self.wall_rects)
        self.map_state = {
            "door_rect": self.door_rect.copy(),
            "door2_rect": self.door2_rect.copy(),
            "wall_rects": [rect.copy() for rect in self.wall_rects],
            "key_rect": self.original_key_rect.copy() if self.original_key_rect else None,
            "grid": [row[:] for row in self.grid]
        }

    def generate_obstacles(self, avoid_rects, max_obs=None):
        target = max_obs if max_obs is not None else OBSTACLE_COUNT
        # 最多尝试 5 次生成连通地图
        for attempt in range(5):
            obs = []
            tries = 0
            while len(obs) < target and tries < 2000:
                tries += 1
                x = random.randint(OBSTACLE_MARGIN, SCREEN_WIDTH - OBSTACLE_WIDTH - OBSTACLE_MARGIN)
                y = random.randint(OBSTACLE_MARGIN, SCREEN_HEIGHT - OBSTACLE_HEIGHT - OBSTACLE_MARGIN)
                rect = pygame.Rect(x, y, OBSTACLE_WIDTH, OBSTACLE_HEIGHT)
                if rect.collidelist(avoid_rects) != -1:
                    continue
                # 间距检查
                min_gap = GUARD_SIZE + PLAYER_SIZE + 8
                if any(rect.inflate(min_gap, min_gap).colliderect(o) for o in obs):
                    continue
                obs.append(rect)
            # 连通性测试：用 BFS 检查两门之间是否存在路径
            if self.check_doors_connected(obs):
                return obs
            # 不连通，减少障碍物数量再试
            target = max(5, target - 3)
        return obs   # 返回最后生成的结果

    def check_doors_connected(self, walls):
        """使用 BFS 检查两个门之间是否连通（忽略墙壁）"""
        # 构建网格（类似 build_grid）
        grid = self.build_grid(walls)
        start_cell = self.get_cell_from_pos(self.door_rect.center)
        goal_cell = self.get_cell_from_pos(self.door2_rect.center)
        if not grid or start_cell is None or goal_cell is None:
            return True  # 保守
        q = deque([start_cell])
        visited = set([start_cell])
        while q:
            cx, cy = q.popleft()
            if (cx, cy) == goal_cell:
                return True
            for dx, dy in [(1,0),(-1,0),(0,1),(0,-1)]:
                nx, ny = cx+dx, cy+dy
                if 0 <= nx < len(grid[0]) and 0 <= ny < len(grid):
                    if grid[ny][nx] == 0 and (nx, ny) not in visited:
                        visited.add((nx, ny))
                        q.append((nx, ny))
        return False

    def get_cell_from_pos(self, pos):
        col = int(pos[0] // GRID_CELL_SIZE)
        row = int(pos[1] // GRID_CELL_SIZE)
        if 0 <= col < SCREEN_WIDTH//GRID_CELL_SIZE and 0 <= row < SCREEN_HEIGHT//GRID_CELL_SIZE:
            return (col, row)
        return None

    def place_key(self, avoid_rects, walls):
        tries = 0
        while tries < 1000:
            tries += 1
            x = random.randint(OBSTACLE_MARGIN, SCREEN_WIDTH - KEY_SIZE - OBSTACLE_MARGIN)
            y = random.randint(OBSTACLE_MARGIN, SCREEN_HEIGHT - KEY_SIZE - OBSTACLE_MARGIN)
            rect = pygame.Rect(x, y, KEY_SIZE, KEY_SIZE)
            if rect.collidelist(avoid_rects) != -1:
                continue
            if any(rect.colliderect(w) for w in walls):
                continue
            return rect
        return None

    def build_grid(self, walls):
        cols = SCREEN_WIDTH // GRID_CELL_SIZE
        rows = SCREEN_HEIGHT // GRID_CELL_SIZE
        grid = [[0 for _ in range(cols)] for _ in range(rows)]
        inflate_amt = GUARD_SIZE // 2 + 2
        inflated = [w.inflate(inflate_amt * 2, inflate_amt * 2) for w in walls]
        for row in range(rows):
            for col in range(cols):
                cell = pygame.Rect(col * GRID_CELL_SIZE, row * GRID_CELL_SIZE, GRID_CELL_SIZE, GRID_CELL_SIZE)
                if any(cell.colliderect(w) for w in inflated):
                    grid[row][col] = 1
        return grid

    # ============ 更新 ============
    def update(self):
        if self.game_over or not self.started:
            return
        keys = pygame.key.get_pressed()

        if self.game_type == "chase":
            # 追捕模式：玩家守卫可能为 Player 或 Guard（AI对局）
            # 更新玩家守卫：若为 Player 则传入按键，否则作为 Guard 调用其 update
            player_guard_rects = []
            for pg in self.player_guards:
                if isinstance(pg, Player):
                    pg.update(keys, self.wall_rects)
                else:
                    # Guard类的 update 需要 target, walls, grid, all_guards
                    pg.update(self.ai_runner if self.ai_runner else self.player,
                              self.wall_rects, self.grid, all_guards=self.guards + [g for g in self.player_guards if isinstance(g, Guard)])
                player_guard_rects.append(pg.rect)
            # AI 守卫
            all_guard_rects = player_guard_rects + [g.rect for g in self.guards]
            for guard in self.guards:
                guard.update(self.ai_runner if self.ai_runner else self.player,
                             self.wall_rects, self.grid, all_guards=self.guards + [g for g in self.player_guards if isinstance(g, Guard)])
            # AI 跑者（传入守卫位置用于躲避）
            if self.ai_runner:
                # 传入钥匙位置让 AI 跑者主动去找
                key_pos = self.key_rect.center if self.key_rect else None
                self.ai_runner.update(self.wall_rects, self.grid, self.door_rect,
                                      guard_rects=all_guard_rects, key_pos=key_pos)
                # 跑者捡钥匙（仅钥匙需求模式）
                key_req = self.runner_key_req_choices[self.runner_key_req_idx] == "需要"
                if key_req and self.key_rect and self.ai_runner.rect.colliderect(self.key_rect):
                    self.ai_runner.has_key = True
                    self.key_rect = None
                # 检查碰撞（玩家控制的守卫抓住跑者）
                for pg in self.player_guards:
                    if pg.rect.colliderect(self.ai_runner.rect):
                        self.game_over = True
                        self.win = True
                        self.result = "win"
                        print("win")
                for guard in self.guards:
                    if guard.rect.colliderect(self.ai_runner.rect):
                        self.game_over = True
                        self.win = True
                        self.result = "win"
                        print("win")
                # 跑者到达任一扇门（检测碰撞或近距接触）
                key_req = self.runner_key_req_choices[self.runner_key_req_idx] == "需要"
                if (self.ai_runner.has_key or not key_req):
                    for d in self.door_rects:
                        if (self.ai_runner.rect.colliderect(d) or
                            math.hypot(self.ai_runner.rect.centerx - d.centerx,
                                       self.ai_runner.rect.centery - d.centery) < 25):
                            self.game_over = True
                            self.win = False
                            self.result = "defeated"
                            print("defeated")
                            break
        else:
            # 逃逸模式：可能由玩家控制或由 AI 控制囚徒
            if self.player:
                # 玩家控制跑者
                self.player.update(keys, self.wall_rects)
                for guard in self.guards:
                    guard.update(self.player, self.wall_rects, self.grid, all_guards=self.guards)
                    if guard.rect.colliderect(self.player.rect):
                        self.game_over = True
                        self.win = False
                        self.result = "defeated"
                        print("defeated")
                if self.key_rect and self.player.rect.colliderect(self.key_rect):
                    self.has_key = True
                    self.key_rect = None
                # 玩家囚徒无需钥匙即可开门
                if self.player.rect.colliderect(self.door_rect) and (self.has_key or not self.key_rect):
                    self.game_over = True
                    self.win = True
                    self.result = "win"
                    print("win")
            elif self.ai_runner:
                # AI 控制囚徒（观察模式或 AI 对局）
                for guard in self.guards:
                    guard.update(self.ai_runner, self.wall_rects, self.grid, all_guards=self.guards)
                    if guard.rect.colliderect(self.ai_runner.rect):
                        self.game_over = True
                        self.win = False
                        self.result = "defeated"
                        print("defeated")
                # AI 囚徒更新
                key_pos = self.key_rect.center if self.key_rect else None
                self.ai_runner.update(self.wall_rects, self.grid, self.door_rect,
                                      guard_rects=[g.rect for g in self.guards], key_pos=key_pos)
                if self.key_rect and self.ai_runner.rect.colliderect(self.key_rect):
                    self.ai_runner.has_key = True
                    self.key_rect = None
                if self.ai_runner.has_key and self.ai_runner.rect.colliderect(self.door_rect):
                    self.game_over = True
                    self.win = True
                    self.result = "win"
                    print("win")

    # ============ 绘制 ============
    def draw_grid(self):
        for x in range(0, SCREEN_WIDTH, 50):
            pygame.draw.line(self.screen, GRID_COLOR, (x, 0), (x, SCREEN_HEIGHT), 1)
        for y in range(0, SCREEN_HEIGHT, 50):
            pygame.draw.line(self.screen, GRID_COLOR, (0, y), (SCREEN_WIDTH, y), 1)

    def draw(self):
        self.screen.fill(DARK_BLUE)
        self.draw_grid()

        for wall in self.wall_rects:
            pygame.draw.rect(self.screen, OBSTACLE_COLOR, wall, border_radius=8)
            pygame.draw.rect(self.screen, OBSTACLE_BORDER_COLOR, wall, 2, border_radius=8)

        # 门绘制：始终绿色，根据钥匙状态叠加锁/解锁图标
        key_required = self.runner_key_req_choices[self.runner_key_req_idx] == "需要"
        if self.game_type == "chase" and self.ai_runner:
            has_key = self.ai_runner.has_key
        else:
            has_key = self.has_key
        for dr in self.door_rects:
            # 门体始终为绿色
            pygame.draw.rect(self.screen, DOOR_COLOR, dr, border_radius=8)
            pygame.draw.rect(self.screen, BLACK, dr, 2, border_radius=8)
            # 门缝线
            pygame.draw.line(self.screen, BLACK, (dr.centerx, dr.top + 12),
                             (dr.centerx, dr.bottom - 12), 2)
            # 门把手
            pygame.draw.circle(self.screen, BLACK, (dr.centerx + 8, dr.centery), 4)
            # 钥匙锁状态图标（仅钥匙需求模式）
            if key_required:
                lock_size = 16
                lock_x = dr.centerx - lock_size // 2
                lock_y = dr.top - lock_size - 4
                if has_key:
                    # 已解锁：绿色开锁图标
                    unlock_text = self.small_font.render("🔓", True, GREEN)
                    self.screen.blit(unlock_text, (lock_x - 4, lock_y - 4))
                else:
                    # 未解锁：红色闭锁图标
                    lock_text = self.small_font.render("🔒", True, RED)
                    self.screen.blit(lock_text, (lock_x - 4, lock_y - 4))

        # 钥匙绘制（Chase/Escape 都需要）
        if self.key_rect:
            pygame.draw.rect(self.screen, KEY_COLOR, self.key_rect, border_radius=6)
            pygame.draw.line(self.screen, KEY_HINT_COLOR, (self.key_rect.left + 4, self.key_rect.centery),
                             (self.key_rect.right - 4, self.key_rect.centery), 2)
            pygame.draw.circle(self.screen, KEY_HINT_COLOR, (self.key_rect.centerx + 4, self.key_rect.centery), 3)

        if self.game_type == "chase":
            # 绘制 AI 跑者
            if self.ai_runner:
                self.ai_runner.draw(self.screen)
            # 绘制玩家守卫（可能为 Player 或 Guard）
            for idx, pg in enumerate(self.player_guards):
                # 圆形视野
                vision_surf = pygame.Surface((SCREEN_WIDTH, SCREEN_HEIGHT), pygame.SRCALPHA)
                pygame.draw.circle(vision_surf, (255, 200, 50, 40), pg.rect.center, 150)
                pygame.draw.circle(vision_surf, (255, 200, 50, 80), pg.rect.center, 150, 2)
                self.screen.blit(vision_surf, (0, 0))
                # 身体
                pygame.draw.rect(self.screen, pg.color, pg.rect, border_radius=6)
                pygame.draw.rect(self.screen, BLACK, pg.rect, 2, border_radius=6)
                # 标注：玩家控制或 AI
                if isinstance(pg, Player):
                    label = self.small_font.render("P1→" if pg.control == "arrows" else "P2←", True, WHITE)
                else:
                    label = self.small_font.render("AI守卫", True, WHITE)
                self.screen.blit(label, (pg.rect.x, pg.rect.y - 16))
        else:
            # 逃逸模式：绘制玩家跑者或 AI 囚徒
            if self.player:
                self.player.draw(self.screen)
            elif self.ai_runner:
                self.ai_runner.draw(self.screen)

        for guard in self.guards:
            guard.draw(self.screen)

        # HUD
        mode_map = {"escape": "逃逸", "chase": "追捕"}
        key_required = self.runner_key_req_choices[self.runner_key_req_idx] == "需要"
        if key_required:
            if self.game_type == "chase" and self.ai_runner:
                key_status = "🔓已解锁" if self.ai_runner.has_key else "🔒待取钥匙"
            else:
                key_status = "🔓已解锁" if self.has_key else "🔒待取钥匙"
        else:
            key_status = "🚪无需钥匙"
        if self.game_type == "chase":
            if self.is_ai_watch:
                info = self.small_font.render("AI观看  R=Reset", True, HUD_COLOR)
            elif not self.is_ai_watch:
                info = self.small_font.render("P1=Arrows  P2=WASD  R=Reset", True, HUD_COLOR)
            status = self.small_font.render(
                f"{mode_map[self.game_type]}  Guards:{len(self.guards) + len(self.player_guards)}  "
                f"Lv.{self.level}  {key_status}", True, HUD_COLOR)
        else:
            if not self.is_ai_watch:
                info = self.small_font.render("WASD/Arrow=Move  R=Reset", True, HUD_COLOR)
            else:
                info = self.small_font.render("AI观看  R=Reset", True, HUD_COLOR)
            status = self.small_font.render(
                f"{mode_map[self.game_type]}  Guards:{len(self.guards)}  "
                f"Lv.{self.level}  Mode:{self.mode}  {key_status}", True, HUD_COLOR)
        self.screen.blit(info, (20, 20))
        self.screen.blit(status, (20, 50))
        self.draw_ai_panel()
        if self.mode == "dark" and self.started and self.game_type == "escape":
            self.draw_fog()
            self.draw_hearing_hints()

        # 结束遮罩
        if self.game_over:
            overlay = pygame.Surface((SCREEN_WIDTH, SCREEN_HEIGHT), pygame.SRCALPHA)
            overlay.fill((0, 0, 0, 200))
            self.screen.blit(overlay, (0, 0))
            if self.win:
                msg = self.font.render("胜利！按 R 重新开始", True, GREEN)
            else:
                msg = self.font.render("失败！按 R 重新开始", True, RED)
            result_text = self.small_font.render(self.result or ("win" if self.win else "defeated"), True, HUD_COLOR)
            button_color = (70, 130, 180) if not self.restart_button_rect.collidepoint(pygame.mouse.get_pos()) else (100, 170, 220)
            pygame.draw.rect(self.screen, button_color, self.restart_button_rect, border_radius=10)
            pygame.draw.rect(self.screen, WHITE, self.restart_button_rect, 2, border_radius=10)
            bt = self.small_font.render("重新开始", True, WHITE)
            self.screen.blit(bt, (self.restart_button_rect.centerx - bt.get_width() // 2,
                                  self.restart_button_rect.centery - bt.get_height() // 2))
            self.screen.blit(msg, (SCREEN_WIDTH // 2 - msg.get_width() // 2, SCREEN_HEIGHT // 2 - msg.get_height() // 2 - 20))
            self.screen.blit(result_text, (SCREEN_WIDTH // 2 - result_text.get_width() // 2, SCREEN_HEIGHT // 2 + 20))
        elif not self.started:
            self.draw_start_screen()

        pygame.display.flip()

    # ============ 开始界面 ============
    def draw_start_screen(self):
        self.screen.fill(DARK_BLUE)
        max_focus = self._get_max_focus()
        # 颜色数组：高亮当前焦点行
        c = [HUD_COLOR if self.focus_group == i else GRAY for i in range(max_focus + 1)]
        self.screen.blit(self.font.render("游戏设置", True, HUD_COLOR),
                         (SCREEN_WIDTH // 2 - 80, 20))
        self.screen.blit(self.small_font.render("W/S:选择  A/D:调整  Enter:开始", True, HUD_COLOR),
                         (SCREEN_WIDTH // 2 - 150, 65))

        # 构建菜单行
        lines = []
        guard_vis = self.guard_vision_shape_choices[self.guard_vision_shape_idx]
        runner_vis_shape = self.runner_vision_shape_choices[self.runner_vision_shape_idx]
        play_mode_label = self.play_mode_choices[self.play_mode_idx]

        if self.game_type == "chase":
            pg_label = f"AI守卫数量:   {self.ai_guard_count}" if not self.is_ai_watch else f"AI守卫数量:   {self.ai_guard_count}"
            lines = [
                f"模式:         {play_mode_label}",
                f"可见性:       {self.mode.capitalize()}",
                f"监管者等级:   Lv.{self.level}",
                pg_label,
            ]
            lines.append(f"囚徒难度:     {self.runner_diff_choices[self.runner_diff_idx].capitalize()}")
            lines.append(f"囚徒视野:     {self.runner_vision_choices[self.runner_vision_idx].capitalize()}")
            lines.append(f"囚徒策略:     {self.runner_strategy_choices[self.runner_strategy_idx].capitalize()}")
            lines.append(f"钥匙需求:     {self.runner_key_req_choices[self.runner_key_req_idx]}")
            lines.append(f"监管者视野:   {guard_vis}")
            lines.append(f"囚徒视野形状: {runner_vis_shape}")
            path_label = self.runner_path_level_choices[self.runner_path_level_idx]
            lines.append(f"囚徒路径:     {path_label}")
            ai_path_label = self.ai_path_display_choices[self.ai_path_display_idx]
            lines.append(f"AI路径显示:   {ai_path_label}")
            prisoner_ai_label = self.prisoner_ai_choices[self.prisoner_ai_idx]
            lines.append(f"囚徒AI类型:   {prisoner_ai_label}")
            lines.append(f"拦截数量:     {self.guard_intercept_count}/{self.ai_guard_count}")
        else:
            lines = [
                f"模式:         {play_mode_label}",
                f"可见性:       {self.mode.capitalize()}",
                f"监管者等级:   Lv.{self.level}",
                f"AI监管者数量: {self.ai_guard_count}",
                f"监管者视野:   {guard_vis}",
                f"AI路径显示:   {self.ai_path_display_choices[self.ai_path_display_idx]}",
            ]
            lines.append(f"拦截数量:     {self.guard_intercept_count}/{self.ai_guard_count}")

        # 根据实际 lines 数动态调整颜色数组长度
        line_count = len(lines)
        if len(c) < line_count:
            c.extend([GRAY] * (line_count - len(c)))

        seed_focus_line = self._get_seed_focus()
        if self.seed_locked:
            seed_text = f"种子:         {self.seed:04d}(锁定)"
        elif self.focus_group == seed_focus_line and self.seed_edit_buf:
            seed_text = f"种子:         {self.seed_edit_buf}_"
        else:
            seed_text = f"种子:         {self.seed:04d} (按数字键输入)"
        lines.append(seed_text)

        for i, line in enumerate(lines):
            self.screen.blit(self.small_font.render(
                ("▸ " if i == self.focus_group else "  ") + line, True, c[i] if i < len(c) else GRAY),
                (SCREEN_WIDTH // 2 - 220, 105 + i * 30))
    def draw_ai_panel(self):
        if not self.show_ai_panel:
            return
        panel_width = 280
        panel_height = 150
        panel_x = SCREEN_WIDTH - panel_width - 10
        panel_y = 10
        panel_surface = pygame.Surface((panel_width, panel_height), pygame.SRCALPHA)
        panel_surface.fill((0, 0, 0, 180))
        self.screen.blit(panel_surface, (panel_x, panel_y))

        font = self.small_font
        y_offset = panel_y + 10

        # 监管者信息
        for i, guard in enumerate(self.guards):
            state_text = {
                "patrol": "巡逻", "hear": "听声", "chase": "追逐",
                "search": "搜索", "move_to_memory": "记忆"
            }.get(guard.state, guard.state)
            text = f"监{i+1} Lv{guard.level} {state_text}"
            color = HUD_COLOR
            self.screen.blit(font.render(text, True, color), (panel_x + 10, y_offset))
            y_offset += 20

        # 囚徒信息（仅 chase 模式）
        if self.game_type == "chase" and self.ai_runner:
            runner = self.ai_runner
            if runner.strategy == "rl":
                strat = "RL强化学习"
            elif runner.strategy == "known":
                strat = "已知门"
            else:
                strat = "探索中"
            key_status = "有钥匙" if runner.has_key else "无钥匙"
            if self.door_rects and runner.door_pos:
                target_door = "左门" if runner.door_pos == self.door_rects[0].center else "右门"
            else:
                target_door = "未知"
            text = f"囚徒: {strat} {key_status} 目标{target_door}"
            self.screen.blit(font.render(text, True, HUD_COLOR), (panel_x + 10, y_offset))
            y_offset += 20
            # 显示当前路径长度
            if runner.path:
                path_len = len(runner.path)
                self.screen.blit(font.render(f"路径长: {path_len}", True, HUD_COLOR), (panel_x + 10, y_offset))
    # ============ 黑暗模式 ============
    def draw_fog(self):
        fog = pygame.Surface((SCREEN_WIDTH, SCREEN_HEIGHT), pygame.SRCALPHA)
        fog.fill((0, 0, 0, 220))
        pygame.draw.circle(fog, (0, 0, 0, 0), self.player.rect.center, 160)
        self.screen.blit(fog, (0, 0))

    def draw_hearing_hints(self):
        for guard in self.guards:
            if guard.state == "hear" and guard.last_heard_pos:
                dx = guard.last_heard_pos[0] - self.player.rect.centerx
                dy = guard.last_heard_pos[1] - self.player.rect.centery
                dist = math.hypot(dx, dy)
                if dist == 0:
                    continue
                dir_x, dir_y = dx / dist, dy / dist
                sx, sy = self.player.rect.center
                ex, ey = sx + dir_x * 90, sy + dir_y * 90
                pygame.draw.line(self.screen, YELLOW, (sx, sy), (ex, ey), 3)
                perp = (-dir_y, dir_x)
                h1 = (ex - dir_x * 14 + perp[0] * 7, ey - dir_y * 14 + perp[1] * 7)
                h2 = (ex - dir_x * 14 - perp[0] * 7, ey - dir_y * 14 - perp[1] * 7)
                pygame.draw.polygon(self.screen, YELLOW, ((ex, ey), h1, h2))

    def create_guards(self):
        return self.guards  # 不在这里创建了

    def run(self):
        while self.running:
            self.handle_events()
            self.update()
            self.draw()
            self.clock.tick(FPS)
        pygame.quit()
        sys.exit()

if __name__ == "__main__":
    game = Game()
