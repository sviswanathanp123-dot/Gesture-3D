import pygame
import sys

# -----------------------------
# Pygame Setup
# -----------------------------
pygame.init()

WIDTH = 900
HEIGHT = 600

screen = pygame.display.set_mode((WIDTH, HEIGHT))
pygame.display.set_caption("Gesture3D - 3D Workspace")

clock = pygame.time.Clock()

# -----------------------------
# Main Loop
# -----------------------------
running = True

while running:

    for event in pygame.event.get():

        if event.type == pygame.QUIT:
            running = False

    # Background
    screen.fill((20, 20, 30))

    # Workspace title
    font = pygame.font.Font(None, 36)

    text = font.render(
        "Gesture 3D Workspace",
        True,
        (255, 255, 255)
    )

    screen.blit(text, (30, 30))

    # Simple 3D-style cube
    points = [
        (350, 220),
        (500, 220),
        (500, 370),
        (350, 370),

        (400, 170),
        (550, 170),
        (550, 320),
        (400, 320)
    ]

    # Front square
    pygame.draw.polygon(
        screen,
        (80, 160, 255),
        [
            points[0],
            points[1],
            points[2],
            points[3]
        ]
    )

    # Back square
    pygame.draw.polygon(
        screen,
        (50, 100, 180),
        [
            points[4],
            points[5],
            points[6],
            points[7]
        ]
    )

    # Connecting lines
    for a, b in [
        (0, 4),
        (1, 5),
        (2, 6),
        (3, 7)
    ]:
        pygame.draw.line(
            screen,
            (255, 255, 255),
            points[a],
            points[b],
            3
        )

    pygame.display.flip()

    clock.tick(60)

pygame.quit()
sys.exit()
