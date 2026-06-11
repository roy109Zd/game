"""
训练囚徒 (Runner) 智能体 —— 匹配游戏实际 Chase 地图和守卫逻辑。
使用 seed=42 生成障碍物，3个AI守卫，无需钥匙。
加入移动平滑度惩罚，防止前后抖动。

用法:
    python train_RL.py                          # 从头训练
    python train_RL.py --resume runner_enhanced  # 从已有模型继续
    python train_RL.py --model my_model          # 保存到指定文件名
"""

import numpy as np
import gymnasium as gym
from gymnasium import spaces
import random
import math
import sys
import argparse
from collections import deque
from stable_baselines3 import PPO
from stable_baselines3.common.env_checker import check_env

# ==================== 用户配置区域 ====================
TRAIN_EPISODES = 2000               # 训练轮数（episode），设为 None 则使用 TIMESTEPS
TIMESTEPS = 500_000                  # 当 TRAIN_EPISODES 为 None 时，训练总步数
MODEL_SAVE_PATH = "/root/RL_GAME/models/runner_enhanced"   # 保存路径（不含 .zip）
RESUME_MODEL_PATH = "/root/RL_GAME/models/runner_enhanced" # 从已有模型继续，设为 None 则从头开始
VERBOSE = 1                          # 训练日志级别 0=静默,1=正常
EARLY_STOP_REWARD_THRESHOLD = 150    # 平均奖励超过此值时早停（None 为禁用）
EARLY_STOP_WINDOW = 50               # 计算平均奖励的最近 episode 窗口大小
TRAIN_MODE = "normal"                 # 训练模式: "normal"=标准3守卫, "door_guard"=2守卫守门+1巡逻
# ====================================================

SCREEN_WIDTH = 1000
SCREEN_HEIGHT = 700
GRID_CELL_SIZE = 25
GRID_COLS = SCREEN_WIDTH // GRID_CELL_SIZE
GRID_ROWS = SCREEN_HEIGHT // GRID_CELL_SIZE
OBSTACLE_COUNT = 14
OBSTACLE_WIDTH = 80
OBSTACLE_HEIGHT = 40
OBSTACLE_MARGIN = 40
GUARD_SIZE = 24

# 反向动作对：用于检测前后抖动
OPPOSITE_ACTIONS = {(0, 1), (1, 0), (2, 3), (3, 2)}


class RunnerEnv(gym.Env):
    """40×28 网格，匹配游戏 Chase 地图（左门/右门，3守卫，14障碍物）"""
    def __init__(self, seed=42, max_steps=400, mode="normal"):
        super().__init__()
        self.grid_cols = GRID_COLS
        self.grid_rows = GRID_ROWS
        self.max_steps = max_steps
        self.seed_val = seed
        self.mode = mode
        # ★ 先定义位置属性，再生成墙（_generate_walls 需要这些值）
        # Chase 模式：门在左右两侧中间
        self.doors = [(1, GRID_ROWS // 2), (GRID_COLS - 2, GRID_ROWS // 2)]
        self.runner_start = (20, 1)
        if mode == "door_guard":
            # 模式2：两个守卫守门，一个巡逻
            self.guard_starts = [
                (2, GRID_ROWS // 2),           # 左门守卫
                (GRID_COLS - 3, GRID_ROWS // 2),  # 右门守卫
                (20, GRID_ROWS // 2),          # 中间巡逻
            ]
        else:
            # 模式1（默认）：标准3守卫（匹配游戏 chase_guard_pos 前3个）
            self.guard_starts = [(16, 14), (24, 14), (4, 4)]
        # ★ 现在生成墙，self.guard_starts/runner_start/doors 都已就绪
        self.walls = self._generate_walls(seed)

        self.action_space = spaces.Discrete(4)
        # 30维：runner(2) + 3 guards(6) + 2 doors(4) + 8 rays + 10 填充
        self.observation_space = spaces.Box(
            low=0, high=1, shape=(30,), dtype=np.float32)

        # 平滑度追踪
        self._prev_action = None
        self._smoothness_penalty_coeff = 0.5

    def _generate_walls(self, seed):
        """生成与游戏 Chase 模式(OBSTACLE_COUNT//2=14) 匹配的障碍物"""
        rng = random.Random(seed)
        walls = set()
        # 边界
        for x in range(GRID_COLS):
            walls.add((x, 0))
            walls.add((x, GRID_ROWS - 1))
        for y in range(GRID_ROWS):
            walls.add((0, y))
            walls.add((GRID_COLS - 1, y))
        # 避让区域：守卫出生点+囚徒起点
        avoid_cells = set()
        for gx, gy in self.guard_starts + [self.runner_start]:
            for dx in range(-2, 3):
                for dy in range(-2, 3):
                    avoid_cells.add((gx + dx, gy + dy))
        # 门位置不能有障碍物
        for dx, dy in self.doors:
            for ddx in range(-1, 2):
                for ddy in range(-1, 2):
                    avoid_cells.add((dx + ddx, dy + ddy))
        # 生成障碍物（矩形，匹配游戏）
        obs_rects = []
        for _ in range(2000):
            if len(obs_rects) >= OBSTACLE_COUNT:
                break
            x = rng.randint(OBSTACLE_MARGIN,
                            SCREEN_WIDTH - OBSTACLE_WIDTH - OBSTACLE_MARGIN)
            y = rng.randint(OBSTACLE_MARGIN,
                            SCREEN_HEIGHT - OBSTACLE_HEIGHT - OBSTACLE_MARGIN)
            left = x // GRID_CELL_SIZE
            right = (x + OBSTACLE_WIDTH) // GRID_CELL_SIZE
            top = y // GRID_CELL_SIZE
            bottom = (y + OBSTACLE_HEIGHT) // GRID_CELL_SIZE
            cells = set()
            for gy in range(top, bottom + 1):
                for gx in range(left, right + 1):
                    cells.add((gx, gy))
            # 检查是否与避让区域冲突
            if cells & avoid_cells:
                continue
            # 检查与已有障碍物间距
            gap = 3
            too_close = False
            for ox, oy, ow, oh in obs_rects:
                if (abs(x - ox) < ow + gap * GRID_CELL_SIZE and
                    abs(y - oy) < oh + gap * GRID_CELL_SIZE):
                    too_close = True
                    break
            if too_close:
                continue
            obs_rects.append((x, y, OBSTACLE_WIDTH, OBSTACLE_HEIGHT))
            walls |= cells
        return walls

    def _is_walkable(self, pos):
        x, y = pos
        return (0 <= x < self.grid_cols and 0 <= y < self.grid_rows
                and pos not in self.walls)

    def _move(self, pos, action):
        x, y = pos
        if action == 0:   return (x, y - 1)
        elif action == 1: return (x, y + 1)
        elif action == 2: return (x - 1, y)
        else:             return (x + 1, y)

    def _guard_move_toward(self, gpos, target):
        """守卫移动：A*近似，选曼哈顿距离最短的可达邻居"""
        gx, gy = gpos
        tx, ty = target
        best, best_d = gpos, abs(gx - tx) + abs(gy - ty)
        for dx, dy in [(0, -1), (0, 1), (-1, 0), (1, 0)]:
            nx, ny = gx + dx, gy + dy
            if self._is_walkable((nx, ny)):
                d = abs(nx - tx) + abs(ny - ty)
                if d < best_d or (d == best_d and random.random() < 0.1):
                    best_d, best = d, (nx, ny)
        return best

    def _guard_chase(self, gpos, rpos, action_idx):
        """不同守卫不同追逐策略：0=普通追击, 1=普通追击, 2=拦截预测"""
        tx, ty = rpos
        if action_idx == 2:  # 拦截型：预测囚徒目标门
            # 判断囚徒更近哪个门
            d0 = abs(rpos[0] - self.doors[0][0]) + abs(rpos[1] - self.doors[0][1])
            d1 = abs(rpos[0] - self.doors[1][0]) + abs(rpos[1] - self.doors[1][1])
            target_door = self.doors[0] if d0 <= d1 else self.doors[1]
            # 朝门方向拦截
            door_dx = target_door[0] - rpos[0]
            door_dy = target_door[1] - rpos[1]
            # 拦截点：囚徒到门路径的 45% 处
            ix = rpos[0] + int(door_dx * 0.45)
            iy = rpos[1] + int(door_dy * 0.45)
            tx, ty = ix, iy
        # 曼哈顿追逐
        gx, gy = gpos
        best, best_d = gpos, abs(gx - tx) + abs(gy - ty)
        for dx, dy in [(0, -1), (0, 1), (-1, 0), (1, 0)]:
            nx, ny = gx + dx, gy + dy
            if self._is_walkable((nx, ny)):
                d = abs(nx - tx) + abs(ny - ty)
                if d < best_d:
                    best_d, best = d, (nx, ny)
        return best

    def _raycast(self, pos, dx, dy, max_dist=8):
        x, y = pos
        for d in range(1, max_dist + 1):
            nx, ny = int(x + dx * d), int(y + dy * d)
            if not (0 <= nx < self.grid_cols and 0 <= ny < self.grid_rows):
                return d / max_dist
            if (nx, ny) in self.walls:
                return d / max_dist
        return 1.0

    def _get_obs(self):
        def norm(p):
            return (p[0] / (self.grid_cols - 1), p[1] / (self.grid_rows - 1))
        rx, ry = norm(self.runner_pos)
        g1x, g1y = norm(self.guards[0])
        g2x, g2y = norm(self.guards[1])
        g3x, g3y = norm(self.guards[2])
        d1x, d1y = norm(self.doors[0])
        d2x, d2y = norm(self.doors[1])
        dirs = [(0, -1), (0, 1), (-1, 0), (1, 0),
                (-1, -1), (1, -1), (-1, 1), (1, 1)]
        rays = [self._raycast(self.runner_pos, dx, dy) for dx, dy in dirs]
        obs = np.array(
            [rx, ry, g1x, g1y, g2x, g2y, g3x, g3y, d1x, d1y, d2x, d2y]
            + rays + [0.0] * 10,
            dtype=np.float32)
        return obs

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        self.runner_pos = self.runner_start
        self.guards = [list(g) for g in self.guard_starts]
        self.steps = 0
        self._prev_action = None
        self._prev_dist = min(
            abs(self.runner_pos[0] - d[0]) + abs(self.runner_pos[1] - d[1])
            for d in self.doors)
        return self._get_obs(), {}

    def step(self, action):
        # ---- 1. 移动囚徒 ----
        new_runner = self._move(self.runner_pos, action)
        if self._is_walkable(new_runner):
            self.runner_pos = new_runner

        # ---- 2. 移动守卫（匹配游戏行为：2追击+1拦截） ----
        for i in range(len(self.guards)):
            self.guards[i] = self._guard_chase(
                self.guards[i], self.runner_pos, i)

        self.steps += 1
        done = False

        # ---- 3. 距离奖励 ----
        dist = min(
            abs(self.runner_pos[0] - d[0]) + abs(self.runner_pos[1] - d[1])
            for d in self.doors)
        progress = self._prev_dist - dist
        self._prev_dist = dist

        reward = progress * 0.5  # 接近门奖励

        # ---- 4. 平滑度惩罚：防止前后抖动 ----
        if self._prev_action is not None:
            key = (self._prev_action, action)
            if key in OPPOSITE_ACTIONS:
                reward -= 1.5  # 反向抖动重罚

        self._prev_action = action

        # ---- 5. 门附近有守卫惩罚 -前往有守卫把守的门重罚 ----
        for di, d in enumerate(self.doors):
            door_dist = abs(self.runner_pos[0] - d[0]) + abs(self.runner_pos[1] - d[1])
            if door_dist <= 6:  # 距门 6 格以内
                for gi, g in enumerate(self.guards):
                    gd = abs(g[0] - d[0]) + abs(g[1] - d[1])
                    if gd <= 6:  # 有守卫也在门附近
                        # 离门越近、守卫越近，惩罚越大
                        penalty = -30 * (1 - door_dist / 7) * (1 - gd / 7)
                        reward += penalty
                        break

        # ---- 6. 被守卫抓住 ----
        caught = any(
            self.runner_pos == tuple(g)
            or abs(self.runner_pos[0] - g[0]) + abs(self.runner_pos[1] - g[1]) <= 1
            for g in self.guards)
        if caught:
            reward -= 80.0
            done = True

        # ---- 7. 到达任意门 ----
        escaped = any(
            abs(self.runner_pos[0] - d[0]) + abs(self.runner_pos[1] - d[1]) <= 1
            for d in self.doors)
        if escaped:
            reward += 100.0
            done = True

        # ---- 8. 超时 ----
        if self.steps >= self.max_steps:
            done = True

        return self._get_obs(), reward, done, False, {}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--resume", type=str, default=RESUME_MODEL_PATH,
                        help="从已有模型继续训练（覆盖配置）")
    parser.add_argument("--model", type=str, default=MODEL_SAVE_PATH,
                        help="保存文件名（覆盖配置）")
    parser.add_argument("--timesteps", type=int, default=None,
                        help="训练步数（覆盖配置，优先级高于 TRAIN_EPISODES）")
    parser.add_argument("--episodes", type=int, default=None,
                        help="训练轮数（覆盖配置）")
    args = parser.parse_args()

    # 参数合并：CLI 参数优先于配置文件
    resume_path = args.resume
    save_path = args.model
    train_episodes = args.episodes if args.episodes is not None else TRAIN_EPISODES
    train_timesteps = args.timesteps if args.timesteps is not None else TIMESTEPS
    verbose = VERBOSE

    # 训练模式："normal" 或 "door_guard"
    train_mode = TRAIN_MODE
    env = RunnerEnv(seed=42, mode=train_mode)
    check_env(env, warn=True)
    print(f"训练模式: {train_mode}")

    # ---- 加载或创建模型 ----
    if resume_path:
        print(f"从 {resume_path}.zip 继续训练 ...")
        model = PPO.load(resume_path, env=env)
    else:
        print("从头开始训练新模型 ...")
        model = PPO("MlpPolicy", env, verbose=verbose, learning_rate=3e-4,
                     n_steps=2048, batch_size=64, n_epochs=10,
                     tensorboard_log="./logs")

    # ---- 奖励记录（用于早停） ----
    recent_rewards = []

    # ---- 训练循环 ----
    if train_episodes is not None:
        # --- 按 Episode 数训练 ---
        print(f"训练 {train_episodes} 个 episode ...")
        # 每批学 10000 步再评估，让模型有足够梯度更新
        steps_per_eval = max(model.n_steps * 5, 10000)
        ep = 0
        total_timesteps_so_far = 0
        while ep < train_episodes:
            # 学一批（足够多的步数，让策略有明显进步）
            model.learn(total_timesteps=steps_per_eval,
                        reset_num_timesteps=(total_timesteps_so_far == 0))
            total_timesteps_so_far += steps_per_eval

            # 用当前策略采样评估奖励（多次取平均更稳定）
            eval_rewards = []
            for _ in range(3):
                obs, _ = env.reset()
                ep_reward = 0.0
                done = False
                while not done:
                    action, _ = model.predict(obs, deterministic=True)
                    obs, reward, done, _, _ = env.step(int(action))
                    ep_reward += reward
                eval_rewards.append(ep_reward)
            avg_eval = sum(eval_rewards) / len(eval_rewards)
            recent_rewards.append(avg_eval)
            if len(recent_rewards) > EARLY_STOP_WINDOW:
                recent_rewards.pop(0)
            overall_avg = sum(recent_rewards) / len(recent_rewards)
            ep += 1

            if verbose:
                print(f"  Episode {ep}/{train_episodes}  "
                      f"奖励={avg_eval:.1f}  "
                      f"平均({len(recent_rewards)}轮)={overall_avg:.1f}  "
                      f"总步数={total_timesteps_so_far}")

            # 早停检查
            if (EARLY_STOP_REWARD_THRESHOLD is not None
                    and overall_avg >= EARLY_STOP_REWARD_THRESHOLD
                    and len(recent_rewards) >= 10):
                print(f"Early Stop: 最近 {len(recent_rewards)} 轮平均奖励 "
                      f"{overall_avg:.1f} >= {EARLY_STOP_REWARD_THRESHOLD}")
                break

            # 定期保存中间结果（每 200 个 episode）
            if ep % 200 == 0:
                checkpoint_path = f"{save_path}_ep{ep}"
                model.save(checkpoint_path)
                print(f"  中间模型已保存: {checkpoint_path}.zip")
    else:
        # --- 按总步数训练 ---
        print(f"训练 {train_timesteps} 步 ...")
        model.learn(total_timesteps=train_timesteps)

    model.save(save_path)
    print(f"最终模型已保存为 {save_path}.zip")