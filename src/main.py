import sys
from game import Game

if __name__ == "__main__":
    seed = None
    for i, arg in enumerate(sys.argv):
        if arg == "--seed" and i + 1 < len(sys.argv):
            try:
                seed = int(sys.argv[i + 1])
            except ValueError:
                print("Invalid seed value, using random seed.")
    game = Game(seed=seed)
    game.run()
