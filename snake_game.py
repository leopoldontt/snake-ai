import pygame
import sys
import random

# Constantes exportáveis (colocar NO TOPO do arquivo)
WIDTH = 600
HEIGHT = 400
BLOCK_SIZE = 20
FPS = 10

# Cores exportáveis
BLACK = (0, 0, 0)
GREEN = (0, 255, 0)
RED = (255, 0, 0)
WHITE = (255, 255, 255)
GRAY = (100, 100, 100)

# ... o resto do código (função run_snake_game() etc) ...

def run_snake_game():
    # Inicialização
    pygame.init()
    WIDTH, HEIGHT = 600, 400
    screen = pygame.display.set_mode((WIDTH, HEIGHT))
    pygame.display.set_caption("Snake Game")
    clock = pygame.time.Clock()

    # Cores
    BLACK = (0, 0, 0)
    GREEN = (0, 255, 0)
    RED = (255, 0, 0)
    WHITE = (255, 255, 255)
    GRAY = (100, 100, 100)

    # Configurações
    BLOCK_SIZE = 20
    FPS = 10

    # Variáveis do jogo
    def reset_game():
        nonlocal snake, dx, dy, food, score, next_direction, game_active
        snake = [(WIDTH//2, HEIGHT//2)]
        dx, dy = BLOCK_SIZE, 0
        next_direction = (dx, dy)
        score = 0
        food = generate_food_position()
        game_active = True

    def generate_food_position():
        while True:
            new_food = (
                random.randint(0, (WIDTH-BLOCK_SIZE)//BLOCK_SIZE) * BLOCK_SIZE,
                random.randint(0, (HEIGHT-BLOCK_SIZE)//BLOCK_SIZE) * BLOCK_SIZE
            )
            if new_food not in snake:
                return new_food

    # Fonte
    font = pygame.font.Font(None, 36)
    big_font = pygame.font.Font(None, 72)

    # Estado inicial
    snake = []
    dx, dy = BLOCK_SIZE, 0
    next_direction = (dx, dy)
    food = (0, 0)
    score = 0
    game_active = True
    reset_game()

    def draw_food():
        pygame.draw.rect(screen, RED, (food[0], food[1], BLOCK_SIZE, BLOCK_SIZE))

    def show_score():
        text = font.render(f"Score: {score}", True, WHITE)
        screen.blit(text, (10, 10))

    def show_game_over():
        screen.fill(BLACK)
        game_over_text = big_font.render("GAME OVER", True, RED)
        screen.blit(game_over_text, (WIDTH//2 - game_over_text.get_width()//2, HEIGHT//2 - 100))
        score_text = font.render(f"Final Score: {score}", True, WHITE)
        screen.blit(score_text, (WIDTH//2 - score_text.get_width()//2, HEIGHT//2))
        restart_text = font.render("Press SPACE to restart", True, GRAY)
        screen.blit(restart_text, (WIDTH//2 - restart_text.get_width()//2, HEIGHT//2 + 50))
        pygame.display.flip()

    # Loop principal
    while True:
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                pygame.quit()
                sys.exit()
            
            if event.type == pygame.KEYDOWN:
                if game_active:
                    if event.key == pygame.K_UP and (dx, dy) != (0, BLOCK_SIZE):
                        next_direction = (0, -BLOCK_SIZE)
                    elif event.key == pygame.K_DOWN and (dx, dy) != (0, -BLOCK_SIZE):
                        next_direction = (0, BLOCK_SIZE)
                    elif event.key == pygame.K_LEFT and (dx, dy) != (BLOCK_SIZE, 0):
                        next_direction = (-BLOCK_SIZE, 0)
                    elif event.key == pygame.K_RIGHT and (dx, dy) != (-BLOCK_SIZE, 0):
                        next_direction = (BLOCK_SIZE, 0)
                else:
                    if event.key == pygame.K_SPACE:
                        reset_game()

        if game_active:
            dx, dy = next_direction
            new_head = (snake[0][0] + dx, snake[0][1] + dy)
            
            # Verificação de colisão corrigida
            if (new_head[0] > WIDTH - BLOCK_SIZE or new_head[0] < 0 or
                new_head[1] > HEIGHT - BLOCK_SIZE or new_head[1] < 0 or
                new_head in snake[1:]):
                game_active = False
            
            snake.insert(0, new_head)
            if snake[0] == food:
                score += 10
                food = generate_food_position()
            else:
                snake.pop()
            
            # Renderização
            screen.fill(BLACK)
            draw_food()
            for segment in snake:
                pygame.draw.rect(screen, GREEN, (segment[0], segment[1], BLOCK_SIZE, BLOCK_SIZE))
            show_score()
        else:
            show_game_over()

        pygame.display.flip()
        clock.tick(FPS)

if __name__ == "__main__":
    run_snake_game()