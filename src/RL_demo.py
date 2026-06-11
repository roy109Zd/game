import pygame
import sys
from game import Game
from ai_runner import AIRunner
from guard import Guard

def main():
    # 初始化游戏（使用固定种子）
    game = Game(seed=42)
    # 将囚徒的 AI 替换为 RL 模型
    if game.ai_runner:
        game.ai_runner.load_rl_model("models/runner_policy.pth")
    # 将所有监管者替换为 RL 模型（可选）
    for guard in game.guards:
        guard.use_rl = True
        guard.load_rl_model("models/guard_policy.pth")
    # 运行游戏
    game.run()

if __name__ == "__main__":
    main()