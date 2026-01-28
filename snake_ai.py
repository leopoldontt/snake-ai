import pygame
import random
import numpy as np
from snake_game import WIDTH, HEIGHT, BLOCK_SIZE

class SnakeAIGame:
    def __init__(self, visual=True):
    self.visual = visual
    if self.visual:
        pygame.init()
        pygame.display.init()  # Garante que o display está inicializado
        self.screen = pygame.display.set_mode((WIDTH, HEIGHT))
        pygame.display.set_caption("Snake AI")
        self.font = pygame.font.SysFont('Arial', 20)  # Fonte pré-carregada
    self.clock = pygame.time.Clock()
    self.reset()

    def reset(self):
        self.snake = [(WIDTH//2, HEIGHT//2)]
        self.direction = (BLOCK_SIZE, 0)
        self.food = self._generate_food()
        self.score = 0
        self.steps = 0
        self.game_over = False
        return self._get_state()

    def _generate_food(self):
        while True:
            food = (
                random.randint(0, (WIDTH-BLOCK_SIZE)//BLOCK_SIZE) * BLOCK_SIZE,
                random.randint(0, (HEIGHT-BLOCK_SIZE)//BLOCK_SIZE) * BLOCK_SIZE
            )
            if food not in self.snake:
                return food

    def _get_state(self):
        """Estado mais rico com 15 dimensões"""
        head_x, head_y = self.snake[0]
        food_x, food_y = self.food
        
        # Estado expandido
        state = [
            # Posição normalizada da cabeça
            head_x / WIDTH,
            head_y / HEIGHT,
            
            # Direção da comida
            (food_x - head_x) / WIDTH,
            (food_y - head_y) / HEIGHT,
            
            # Direção atual
            self.direction[0] / BLOCK_SIZE,
            self.direction[1] / BLOCK_SIZE,
            
            # Perigos em 8 direções
            self._check_danger(head_x - BLOCK_SIZE, head_y),      # esquerda
            self._check_danger(head_x + BLOCK_SIZE, head_y),      # direita
            self._check_danger(head_x, head_y - BLOCK_SIZE),      # cima
            self._check_danger(head_x, head_y + BLOCK_SIZE),      # baixo
            self._check_danger(head_x - BLOCK_SIZE, head_y - BLOCK_SIZE),  # diagonal
            self._check_danger(head_x + BLOCK_SIZE, head_y - BLOCK_SIZE),
            self._check_danger(head_x - BLOCK_SIZE, head_y + BLOCK_SIZE),
            self._check_danger(head_x + BLOCK_SIZE, head_y + BLOCK_SIZE),
            
            # Tamanho relativo da cobra
            len(self.snake) / (WIDTH * HEIGHT / BLOCK_SIZE**2)
        ]
        return np.array(state, dtype=np.float32)

    def _check_danger(self, x, y):
        """Verifica perigos (paredes e corpo)"""
        if (x < 0 or x >= WIDTH or y < 0 or y >= HEIGHT):
            return 1.0
        return 1.0 if (x, y) in self.snake else 0.0

    def step(self, action):
        """Sistema de recompensas melhorado"""
        self.steps += 1
        
        # Mapeamento de ações
        if action == 0 and self.direction != (BLOCK_SIZE, 0):
            self.direction = (-BLOCK_SIZE, 0)
        elif action == 1 and self.direction != (-BLOCK_SIZE, 0):
            self.direction = (BLOCK_SIZE, 0)
        elif action == 2 and self.direction != (0, BLOCK_SIZE):
            self.direction = (0, -BLOCK_SIZE)
        elif action == 3 and self.direction != (0, -BLOCK_SIZE):
            self.direction = (0, BLOCK_SIZE)
        
        # Movimento
        head_x, head_y = self.snake[0]
        new_head = (head_x + self.direction[0], head_y + self.direction[1])
        
        # Verifica colisões
        if (new_head in self.snake or 
            new_head[0] < 0 or new_head[0] >= WIDTH or 
            new_head[1] < 0 or new_head[1] >= HEIGHT):
            self.game_over = True
            return self._get_state(), -10.0, True, {'score': self.score}
        
        # Atualiza posição
        self.snake.insert(0, new_head)
        
        # Recompensas ajustadas
        if new_head == self.food:
            self.score += 10
            self.food = self._generate_food()
            reward = 10.0
            done = False
        else:
            self.snake.pop()
            # Recompensa direcional
            head_x, head_y = self.snake[0]
            dist_before = abs(head_x - self.food[0]) + abs(head_y - self.food[1])
            dist_after = abs(new_head[0] - self.food[0]) + abs(new_head[1] - self.food[1])
            reward = (dist_before - dist_after) * 0.1
            done = False
        
        # Penalidade por loops
        if self.steps > 100 * len(self.snake):
            reward -= 2.0
            done = True
        
        # Renderização
        if self.visual:
            self._render()
        
        return self._get_state(), reward, done, {'score': self.score}

    def _render(self):
        """Renderização melhorada"""
        self.screen.fill((0, 0, 0))
        
        # Comida
        pygame.draw.rect(self.screen, (255, 0, 0), 
                         (self.food[0], self.food[1], BLOCK_SIZE, BLOCK_SIZE))
        
        # Cobra
        for i, segment in enumerate(self.snake):
            color = (0, 255, 0) if i == 0 else (0, 200, 0)
            pygame.draw.rect(self.screen, color,
                             (segment[0], segment[1], BLOCK_SIZE, BLOCK_SIZE))
        
        # Score
        font = pygame.font.Font(None, 36)
        text = font.render(f"Score: {self.score}", True, (255, 255, 255))
        self.screen.blit(text, (10, 10))
        
        pygame.display.flip()
        self.clock.tick(10)

# Teste com IA aleatória
if __name__ == "__main__":
    game = SnakeAIGame(visual=True)
    
    while True:
        action = random.randint(0, 3)
        state, reward, done, info = game.step(action)
        
        if done:
            print(f"Game Over! Score: {info['score']}")
            game.reset()
        
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                pygame.quit()
                exit()