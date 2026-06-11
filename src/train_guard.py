"""
训练监管者 (Guard) 智能体 —— 对抗已训练好的囚徒模型（RL）。
使用 seed=42 固定地图，1个守卫，1个固定囚徒（加载 runner_enhanced）。
观测（守卫）：自身坐标 + 囚徒坐标 + 门坐标 + 8方向射线（共16维）。
动作：上下左右。
奖励：抓住囚徒 +100，囚徒到达门 -80，每步 -0.02，距离越近奖励越高。
支持从头训练或从已有模型继续训练，支持早停。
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
TRAIN_EPISODES = 5000               # 训练轮数（episode），设为 None 则使用 TIMESTEPS
TIMESTEPS = 500_000                  # 当 TRAIN_EPISODES 为 None 时，训练总步数
MODEL_SAVE_PATH = "/root/RL_GAME/models/guard_trained"   # 保存路径（不含 .zip）
RESUME_MODEL_PATH = "/root/RL_GAME/models/guard_trained" # 从已有模型继续，设为 None 则从头开始
VERBOSE = 1                          # 训练日志级别 0=静默,1=正常
EARLY_STOP_REWARD_THRESHOLD = 80     # 平均奖励超过此值时早停（守卫很难达到很高，设80合理）
EARLY_STOP_WINDOW = 50               # 计算平均奖励的最近 episode 窗口大小
# ====================================================

# 与囚徒训练完全相同的常量
SCREEN_WIDTH = 1000
SCREEN_HEIGHT = 700
GRID_CELL_SIZE = 25
GRID_COLS = SCREEN_WIDTH // GRID_CELL_SIZE
GRID_ROWS = SCREEN_HEIGHT // GRID_CELL_SIZE
OBSTACLE_COUNT = 14
OBSTACLE_WIDTH = 80
OBSTACLE_HEIGHT = 40
OBSTACLE_MARGIN = 40

class GuardVsRunnerEnv(gym.Env):
    """1守卫 vs 1固定囚徒（RL模型）"""
    def __init__(self, seed=42, max_steps=400, runner_model_path="/root/RL_GAME/models/runner_enhanced"):
        super().__init__()
        self.grid_cols = GRID_COLS
        self.grid_rows = GRID_ROWS
        self.max_steps = max_steps
        self.walls = self._generate_walls(seed)
        self.doors = [(1, GRID_ROWS // 2), (GRID_COLS - 2, GRID_ROWS // 2)]
        self.guard_start = (16, 14)   # 守卫起始位置（与囚徒训练时守卫1位置一致）
        self.runner_start = (20, 1)   # 囚徒起始位置
        self.action_space = spaces.Discrete(4)
        # 观测（守卫）：自身(2) + 囚徒(2) + 门(4) + 8方向射线 = 16维
        self.observation_space = spaces.Box(low=0, high=1, shape=(16,), dtype=np.float32)

        # 加载固定囚徒模型
        from stable_baselines3 import PPO
        if os.path.exists(runner_model_path + ".zip"):
            self.runner_model = PPO.load(runner_model_path)
        elif os.path.exists(runner_model_path):
            self.runner_model = PPO.load(runner_model_path)
        else:
            raise FileNotFoundError(f"囚徒模型 {runner_model_path}.zip 不存在")
        # 不调用 set_env，避免观测空间检查错误

    def _generate_walls(self, seed):
        rng = random.Random(seed)
        walls = set()
        avoid = [
            (16*GRID_CELL_SIZE, 14*GRID_CELL_SIZE, 24, 24),
            (24*GRID_CELL_SIZE, 14*GRID_CELL_SIZE, 24, 24),
            (4*GRID_CELL_SIZE, 4*GRID_CELL_SIZE, 24, 24),
            (20*GRID_CELL_SIZE, 1*GRID_CELL_SIZE, 20, 20),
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
        # 用于守卫，但这里守卫由RL控制，不需要
        pass

    def _raycast(self, pos, dx, dy, max_dist=8):
        x, y = pos
        for d in range(1, max_dist+1):
            nx, ny = int(x+dx*d), int(y+dy*d)
            if not (0<=nx<self.grid_cols and 0<=ny<self.grid_rows):
                return d/max_dist
            if (nx, ny) in self.walls:
                return d/max_dist
        return 1.0

    def _get_guard_obs(self):
        def norm(p):
            return (p[0]/(self.grid_cols-1), p[1]/(self.grid_rows-1))
        gx, gy = norm(self.guard_pos)
        rx, ry = norm(self.runner_pos)
        d1x, d1y = norm(self.doors[0])
        d2x, d2y = norm(self.doors[1])
        dirs = [(0,-1),(0,1),(-1,0),(1,0),(-1,-1),(1,-1),(-1,1),(1,1)]
        rays = [self._raycast(self.guard_pos, dx, dy) for dx, dy in dirs]
        obs = np.array([gx, gy, rx, ry, d1x, d1y, d2x, d2y] + rays, dtype=np.float32)
        return obs

    def _get_runner_obs(self):
        """为囚徒模型构造30维观测（匹配训练时的空间）"""
        def norm(p):
            return (p[0]/(self.grid_cols-1), p[1]/(self.grid_rows-1))
        # 囚徒自身
        rx, ry = norm(self.runner_pos)
        # 守卫位置：需要提供3个守卫的坐标。实际只有一个真实守卫，其余两个用占位符 (0.5,0.5)
        real_guard = norm(self.guard_pos)
        dummy = (0.5, 0.5)
        g1x, g1y = real_guard
        g2x, g2y = dummy
        g3x, g3y = dummy
        # 门
        d1x, d1y = norm(self.doors[0])
        d2x, d2y = norm(self.doors[1])
        # 8方向射线
        dirs = [(0,-1),(0,1),(-1,0),(1,0),(-1,-1),(1,-1),(-1,1),(1,1)]
        rays = [self._raycast(self.runner_pos, dx, dy) for dx, dy in dirs]
        # 填充10个0
        obs = np.array([rx, ry, g1x, g1y, g2x, g2y, g3x, g3y, d1x, d1y, d2x, d2y] + rays + [0.0]*10, dtype=np.float32)
        return obs

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        self.guard_pos = self.guard_start
        self.runner_pos = self.runner_start
        self.steps = 0
        self._prev_dist = abs(self.guard_pos[0]-self.runner_pos[0]) + abs(self.guard_pos[1]-self.runner_pos[1])
        return self._get_guard_obs(), {}

    def step(self, guard_action):
        # 守卫移动
        new_guard = self._move(self.guard_pos, guard_action)
        if self._is_walkable(new_guard):
            self.guard_pos = new_guard

        # 囚徒决策（使用固定模型）
        runner_obs = self._get_runner_obs()
        runner_action, _ = self.runner_model.predict(runner_obs, deterministic=False)
        new_runner = self._move(self.runner_pos, runner_action)
        if self._is_walkable(new_runner):
            self.runner_pos = new_runner

        self.steps += 1
        done = False
        reward = -0.02

        # 守卫抓住囚徒
        if self.guard_pos == self.runner_pos:
            reward += 100.0
            done = True
        # 囚徒到达门
        if any(abs(self.runner_pos[0]-d[0]) + abs(self.runner_pos[1]-d[1]) <= 1 for d in self.doors):
            reward -= 80.0
            done = True

        # 距离越近奖励越高（额外密集奖励）
        cur_dist = abs(self.guard_pos[0]-self.runner_pos[0]) + abs(self.guard_pos[1]-self.runner_pos[1])
        # 鼓励减少距离
        reward += (self._prev_dist - cur_dist) * 0.05
        # 直接惩罚绝对距离（距离越小惩罚越小，相当于奖励靠近）
        reward -= cur_dist * 0.01
        self._prev_dist = cur_dist

        if self.steps >= self.max_steps:
            done = True

        obs = self._get_guard_obs()
        return obs, reward, done, False, {}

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
    # 创建保存目录
    save_dir = os.path.dirname(MODEL_SAVE_PATH)
    if save_dir and not os.path.exists(save_dir):
        os.makedirs(save_dir)

    env = GuardVsRunnerEnv()
    check_env(env, warn=True)

    # 加载或创建模型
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