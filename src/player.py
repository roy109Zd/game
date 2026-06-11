import pygame
from settings import *

class Player:
    def __init__(self, x, y, control="wasd", speed=PLAYER_SPEED):
        self.rect = pygame.Rect(x, y, PLAYER_SIZE, PLAYER_SIZE)
        self.color = BLUE
        self.speed = speed
        self.vx = 0
        self.vy = 0
        self.control = control  # "wasd" 或 "arrows"

    def update(self, keys, walls):
        dx, dy = 0, 0
        if self.control == "wasd":
            if keys[pygame.K_w]: dy = -1
            if keys[pygame.K_s]: dy = 1
            if keys[pygame.K_a]: dx = -1
            if keys[pygame.K_d]: dx = 1
        elif self.control == "arrows":
            if keys[pygame.K_UP]: dy = -1
            if keys[pygame.K_DOWN]: dy = 1
            if keys[pygame.K_LEFT]: dx = -1
            if keys[pygame.K_RIGHT]: dx = 1
        elif self.control == "both":
            # 同时支持 WASD 和 方向键（按任一组即可）
            if keys[pygame.K_w] or keys[pygame.K_UP]: dy = -1
            if keys[pygame.K_s] or keys[pygame.K_DOWN]: dy = 1
            if keys[pygame.K_a] or keys[pygame.K_LEFT]: dx = -1
            if keys[pygame.K_d] or keys[pygame.K_RIGHT]: dx = 1

        if dx != 0 and dy != 0:
            dx *= 0.707
            dy *= 0.707

        self.vx = dx * self.speed
        self.vy = dy * self.speed

        self.rect.x += self.vx
        for wall in walls:
            if self.rect.colliderect(wall):
                if self.vx > 0:
                    self.rect.right = wall.left
                elif self.vx < 0:
                    self.rect.left = wall.right

        self.rect.y += self.vy
        for wall in walls:
            if self.rect.colliderect(wall):
                if self.vy > 0:
                    self.rect.bottom = wall.top
                elif self.vy < 0:
                    self.rect.top = wall.bottom

        self.rect.clamp_ip(pygame.Rect(0, 0, SCREEN_WIDTH, SCREEN_HEIGHT))

    def draw(self, screen):
        pygame.draw.ellipse(screen, SHADOW_COLOR, self.rect.move(3, 4))
        pygame.draw.ellipse(screen, self.color, self.rect)
        pygame.draw.ellipse(screen, WHITE, self.rect.inflate(-8, -8))
        center = self.rect.center
        pygame.draw.circle(screen, BLACK, (center[0] - 4, center[1] - 3), 3)
        pygame.draw.circle(screen, BLACK, (center[0] + 4, center[1] - 3), 3)

    def get_pos(self):
        return self.rect.center