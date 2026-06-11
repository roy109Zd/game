import pygame

SCREEN_WIDTH = 1000
SCREEN_HEIGHT = 700

WHITE = (255, 255, 255)
BLACK = (0, 0, 0)
RED = (255, 0, 0)
GREEN = (0, 255, 0)
BLUE = (0, 135, 255)
YELLOW = (255, 215, 0)
ORANGE = (255, 165, 0)
GRAY = (128, 128, 128)
DARK_BLUE = (15, 18, 45)
GRID_COLOR = (28, 38, 72)
OBSTACLE_BORDER_COLOR = (90, 90, 90)
CHEST_COLOR = (255, 195, 0)
HUD_COLOR = (225, 225, 225)
SHADOW_COLOR = (12, 18, 40)

PLAYER_SIZE = 20
PLAYER_SPEED = 5
PLAYER_GUARD_SPEED = 2.5

GUARD_SIZE = 24
GUARD_PATROL_SPEED = 2.5
GUARD_HEARING_SPEED = 6.0
GUARD_CHASE_SPEEDS = [2.5, 3.0, 3.5]
ESCAPE_GUARD_CHASE_SPEEDS = [2.5, 3.5, 4.0]
GUARD_SEARCH_DURATION = 60
GUARD_VIEW_DISTANCE = 200
GUARD_VIEW_ANGLE = 90
GUARD_SOUND_RANGE = 950
GUARD_IDLE_SWITCH = 120
SPIN_ROTATION_SPEED = 3
GRID_CELL_SIZE = 25
GUARD_CHASE_LINGER_FRAMES = 30
GUARD_MEMORY_CHANCE = 0.2
GUARD_MEMORY_CHECK_DURATION = 90

STUCK_DETECT_FRAMES = 30
STUCK_DISTANCE_THRESHOLD = 5
STUCK_ESCAPE_ANGLES = [0, 90, 180, 270, 45, 135, 225, 315]

A_STAR_MAX_ITERATIONS = 800

GUARD_PENALTY_RADIUS = 130
GUARD_PENALTY_MAX = 20

GUARD_VISION_SHAPES = ["扇形", "圆形"]
RUNNER_VISION_SHAPES = ["扇形", "圆形"]

OBSTACLE_COLOR = GRAY
OBSTACLE_COUNT = 28
OBSTACLE_WIDTH = 80
OBSTACLE_HEIGHT = 40
OBSTACLE_MARGIN = 40

KEY_SIZE = 18
KEY_COLOR = YELLOW
DOOR_WIDTH = 40
DOOR_HEIGHT = 64
DOOR_COLOR = GREEN
DOOR_LOCKED_COLOR = (0, 120, 0)
KEY_HINT_COLOR = (255, 235, 140)

FPS = 60
PLAYER_START_POS = (60, 60)
MIN_GUARD_DISTANCE = 220

RUNNER_SPEED_BASE = 3.6
RUNNER_VISION_FULL = 9999
RUNNER_VISION_LIMITED = 180
RUNNER_DIFFICULTY = {
    "easy":   {"speed_mult": 0.9, "vision_mult": 0.7, "react_frames": 30},
    "medium": {"speed_mult": 1.0, "vision_mult": 1.0, "react_frames": 15},
    "hard":   {"speed_mult": 1.2, "vision_mult": 1.3, "react_frames": 5},
}

# 新增：AI 行为面板显示开关（默认开启）
SHOW_AI_PANEL = True

def get_chinese_font(size):
    font_names = [
        'SimHei', 'Microsoft YaHei', 'PingFang SC',
        'Noto Sans CJK SC', 'WenQuanYi Micro Hei', 'SimSun'
    ]
    for name in font_names:
        try:
            font = pygame.font.SysFont(name, size)
            if font.render('测', True, WHITE).get_width() > 0:
                return font
        except:
            continue
    return pygame.font.Font(None, size)