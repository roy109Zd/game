"""
训练囚徒 (Runner) 智能体 —— 匹配游戏实际地图和参数。
使用 seed=42 生成障碍物，3个守卫，无需钥匙。
支持从已有模型继续训练，支持早停（根据平均奖励自动停止）。

配置说明（请修改下方 CONFIG 区域）：
- TRAIN_EPISODES: 训练多少轮（episode），设为 None 则用 TIMESTEPS
- TIMESTEPS: 训练总步数，仅在 TRAIN_EPISODES 为 None 时生效
- MODEL_SAVE_PATH: 模型保存路径（不含 .zip 后缀）
- RESUME_MODEL_PATH: 从已有模型继续训练，设为 None 则从头开始
- VERBOSE: 训练时打印信息的级别 (0,1)
- EARLY_STOP_REWARD_THRESHOLD: 平均奖励超过此阈值时早停（None 为禁用）
- EARLY_STOP_WINDOW: 计算平均奖励的最近 episode 窗口大小
"""

import numpy as np
import gymnasium as gym
from gymnasium import spaces
import random
import os
from stable_baselines3 import PPO
from stable_baselines3.common.env_checker import check_env
from stable_baselines3.common.callbacks import BaseCallback

# ==================== 用户配置区域 ====================
TRAIN_EPISODES = 2000               # 训练轮数（episode），设为 None 则使用 TIMESTEPS
TIMESTEPS = 500_000                  # 当 TRAIN_EPISODES 为 None 时，训练总步数
MODEL_SAVE_PATH = "/root/RL_GAME/models/runner_enhanced"   # 保存路径（不含 .zip）
RESUME_MODEL_PATH = "/root/RL_GAME/models/runner_enhanced" # 从已有模型继续，设为 None 则从头开始
VERBOSE = 1                          # 训练日志级别 0=静默,1=正常
EARLY_STOP_REWARD_THRESHOLD = 150    # 平均奖励超过此值时早停（None 为禁用）
EARLY_STOP_WINDOW = 50               # 计算平均奖励的最近 episode 窗口大小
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

class RunnerEnv(gym.Env):
    """40x28 网格，seed=42 障碍物，3守卫（初始在门附近），匹配游戏 Chase 地图"""
    def __init__(self, seed=42, max_steps=400):
        super().__init__()
        self.grid_cols = GRID_COLS
        self.grid_rows = GRID_ROWS
        self.max_steps = max_steps
        self.walls = self._generate_walls(seed)
        self.doors = [(1, GRID_ROWS // 2), (GRID_COLS - 2, GRID_ROWS // 2)]
        # 修改守卫初始位置：放在左门和右门附近
        self.guard_starts = [(3, 14), (5, 14), (37, 14)]   # 左门附近两个，右门附近一个
        self.runner_start = (20, 1)
        self.action_space = spaces.Discrete(4)
        # 30维：runner(2) + 3 guards(6) + 2 doors(4) + 8 rays + 10 填充
        self.observation_space = spaces.Box(low=0, high=1, shape=(30,), dtype=np.float32)

    def _generate_walls(self, seed):
        rng = random.Random(seed)
        walls = set()
        # 更新 avoid 矩形，与新的守卫初始位置对应（每守卫约24x24大小）
        avoid = [
            (3*GRID_CELL_SIZE, 14*GRID_CELL_SIZE, 24, 24),   # 左门附近守卫1
            (5*GRID_CELL_SIZE, 14*GRID_CELL_SIZE, 24, 24),   # 左门附近守卫2
            (37*GRID_CELL_SIZE, 14*GRID_CELL_SIZE, 24, 24),  # 右门附近守卫3
            (20*GRID_CELL_SIZE, 1*GRID_CELL_SIZE, 20, 20),   # 囚徒起始点
        ]
        obs_list = []
        for _ in range(2000):
            if len(obs_list) >= OBSTACLE_COUNT:
                break
            x = rng.randint(OBSTACLE_MARGIN, SCREEN_WIDTH - OBSTACLE_WIDTH - OBSTACLE_MARGIN)
            y = rng.randint(OBSTACLE_MARGIN, SCREEN_HEIGHT - OBSTACLE_HEIGHT - OBSTACLE_MARGIN)
            skip = any(x < ax+aw+30 and x+OBSTACLE_WIDTH > ax-30 and
                       y < ay+ah+30 and y+OBSTACLE_HEIGHT > ay-30
                       for ax, ay, aw, ah in avoid)
            if skip:
                continue
            if any(abs(x-ox) < OBSTACLE_WIDTH+20 and abs(y-oy) < OBSTACLE_HEIGHT+20
                   for ox, oy, _, _ in obs_list):
                continue
            obs_list.append((x, y, OBSTACLE_WIDTH, OBSTACLE_HEIGHT))
        for ox, oy, ow, oh in obs_list:
            left, right = ox // GRID_CELL_SIZE, (ox+ow) // GRID_CELL_SIZE
            top, bottom = oy // GRID_CELL_SIZE, (oy+oh) // GRID_CELL_SIZE
            for gy in range(max(0, top), min(GRID_ROWS, bottom+1)):
                for gx in range(max(0, left), min(GRID_COLS, right+1)):
                    walls.add((gx, gy))
        return walls

    def _is_walkable(self, pos):
        x, y = pos
        return 0 <= x < self.grid_cols and 0 <= y < self.grid_rows and pos not in self.walls

    def _move(self, pos, action):
        x, y = pos
        if action == 0:   return (x, y-1)
        elif action == 1: return (x, y+1)
        elif action == 2: return (x-1, y)
        else:             return (x+1, y)

    def _move_toward(self, pos, target):
        x, y = pos
        tx, ty = target
        best, best_d = pos, abs(x-tx) + abs(y-ty)
        for dx, dy in [(0,-1),(0,1),(-1,0),(1,0)]:
            nx, ny = x+dx, y+dy
            if self._is_walkable((nx, ny)):
                d = abs(nx-tx) + abs(ny-ty)
                if d < best_d:
                    best_d, best = d, (nx, ny)
        return best

    def _raycast(self, pos, dx, dy, max_dist=8):
        x, y = pos
        for d in range(1, max_dist+1):
            nx, ny = int(x+dx*d), int(y+dy*d)
            if not (0<=nx<self.grid_cols and 0<=ny<self.grid_rows):
                return d/max_dist
            if (nx, ny) in self.walls:
                return d/max_dist
        return 1.0

    def _get_obs(self):
        def norm(p):
            return (p[0]/(self.grid_cols-1), p[1]/(self.grid_rows-1))
        rx, ry = norm(self.runner_pos)
        g1x, g1y = norm(self.guards[0])
        g2x, g2y = norm(self.guards[1])
        g3x, g3y = norm(self.guards[2])
        d1x, d1y = norm(self.doors[0])
        d2x, d2y = norm(self.doors[1])
        dirs = [(0,-1),(0,1),(-1,0),(1,0),(-1,-1),(1,-1),(-1,1),(1,1)]
        rays = [self._raycast(self.runner_pos, dx, dy) for dx, dy in dirs]
        obs = np.array(
            [rx, ry, g1x, g1y, g2x, g2y, g3x, g3y, d1x, d1y, d2x, d2y] + rays + [0.0]*10,
            dtype=np.float32)
        return obs

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        self.runner_pos = self.runner_start
        self.guards = [list(g) for g in self.guard_starts]
        self.steps = 0
        self._prev_dist = min(abs(self.runner_pos[0]-d[0]) + abs(self.runner_pos[1]-d[1])
                              for d in self.doors)
        return self._get_obs(), {}

    def step(self, action):
        new_runner = self._move(self.runner_pos, action)
        if self._is_walkable(new_runner):
            self.runner_pos = new_runner
        for i in range(len(self.guards)):
            self.guards[i] = self._move_toward(self.guards[i], self.runner_pos)
        self.steps += 1
        done = False
        reward = -0.02
        # 到门距离减少的正向奖励
        dist = min(abs(self.runner_pos[0]-d[0]) + abs(self.runner_pos[1]-d[1])
                   for d in self.doors)
        reward += (max(40, self._prev_dist) - dist) * 0.05
        self._prev_dist = dist
        # 被抓住
        if any(self.runner_pos == g or
               (abs(self.runner_pos[0]-g[0])+abs(self.runner_pos[1]-g[1])<=1)
               for g in self.guards):
            reward -= 80.0
            done = True
        # 到达门
        if any(abs(self.runner_pos[0]-d[0])+abs(self.runner_pos[1]-d[1])<=1
               for d in self.doors):
            reward += 100.0
            done = True
        if self.steps >= self.max_steps:
            done = True
        return self._get_obs(), reward, done, False, {}

# 自定义回调：支持 episode 计数 + 早停
class CustomCallback(BaseCallback):
    def __init__(self, target_episodes, early_stop_reward=None, early_stop_window=50, verbose=0):
        super().__init__(verbose)
        self.target_episodes = target_episodes
        self.episode_count = 0
        self.early_stop_reward = early_stop_reward
        self.early_stop_window = early_stop_window
        self._buffer = []

    def _on_step(self) -> bool:
        dones = self.locals.get('dones')
        if dones is not None and any(dones):
            if hasattr(self.model, 'ep_info_buffer') and len(self.model.ep_info_buffer) > 0:
                latest = self.model.ep_info_buffer[-1]
                latest_reward = latest.get('r', 0)
            else:
                infos = self.locals.get('infos', [])
                if infos and len(infos) > 0:
                    latest_reward = infos[0].get('episode', {}).get('r', 0)
                else:
                    latest_reward = 0

            self.episode_count += 1
            if self.early_stop_reward is not None:
                self._buffer.append(latest_reward)
                if len(self._buffer) > self.early_stop_window:
                    self._buffer.pop(0)
                if len(self._buffer) >= self.early_stop_window:
                    avg_reward = np.mean(self._buffer)
                    if avg_reward >= self.early_stop_reward:
                        print(f"\n早停触发：最近{self.early_stop_window}个episode平均奖励 {avg_reward:.2f} >= {self.early_stop_reward}，停止训练。")
                        return False

            if self.episode_count >= self.target_episodes:
                print(f"\n已完成目标 episode 数: {self.target_episodes}，停止训练。")
                return False

        return True

if __name__ == "__main__":
    save_dir = os.path.dirname(MODEL_SAVE_PATH)
    if save_dir and not os.path.exists(save_dir):
        os.makedirs(save_dir)

    env = RunnerEnv(seed=42)
    check_env(env, warn=True)

    if RESUME_MODEL_PATH is not None:
        model_path = RESUME_MODEL_PATH if RESUME_MODEL_PATH.endswith('.zip') else RESUME_MODEL_PATH + '.zip'
        if os.path.exists(model_path):
            print(f"从已有模型继续训练: {model_path}")
            model = PPO.load(model_path, env=env)
        else:
            print(f"警告: 模型文件 {model_path} 不存在，将从头开始训练")
            model = PPO("MlpPolicy", env, verbose=VERBOSE, learning_rate=3e-4,
                        n_steps=2048, batch_size=64, n_epochs=10, tensorboard_log="./logs")
    else:
        model = PPO("MlpPolicy", env, verbose=VERBOSE, learning_rate=3e-4,
                    n_steps=2048, batch_size=64, n_epochs=10, tensorboard_log="./logs")

    if TRAIN_EPISODES is not None:
        print(f"训练轮数: {TRAIN_EPISODES} episodes")
        callback = CustomCallback(
            target_episodes=TRAIN_EPISODES,
            early_stop_reward=EARLY_STOP_REWARD_THRESHOLD,
            early_stop_window=EARLY_STOP_WINDOW,
            verbose=VERBOSE
        )
        model.learn(total_timesteps=int(1e8), callback=callback, reset_num_timesteps=False)
    else:
        print(f"训练总步数: {TIMESTEPS} steps")
        model.learn(total_timesteps=TIMESTEPS)

    model.save(MODEL_SAVE_PATH)
    print(f"模型已保存为 {MODEL_SAVE_PATH}.zip")