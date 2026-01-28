"""
Snake AI Player - Carrega modelo treinado e joga indefinidamente
"""
import pygame
import numpy as np
from tensorflow.keras.models import load_model
import os
import csv
from datetime import datetime

# Configurações (consistentes com o treinamento)
WIDTH, HEIGHT = 600, 400
BLOCK_SIZE = 20
FPS = 15

# Cores
BLACK, GREEN, RED, WHITE = (0,0,0), (0,255,0), (255,0,0), (255,255,255)

class SnakeAIPlayer:
    def __init__(self, model_path):
        self.model = load_model(model_path)
        self.env = SnakeGame(visual=True)
        self.stats = {
            "highest_score": 0,
            "total_foods": 0,
            "collisions": {"wall": 0, "body": 0, "starvation": 0},
            "start_time": datetime.now()
        }
        
    def run(self):
        state = self.env.reset()
        while True:
            for event in pygame.event.get():
                if event.type == pygame.QUIT:
                    pygame.quit()
                    return
            
            action = self._predict_action(state)
            next_state, _, done, info = self.env.step(action)
            
            if done:
                self._update_stats(info)
                state = self.env.reset()
                
                # Pausa breve após game over para visualização
                pygame.time.delay(500)
            else:
                state = next_state
    
    def _predict_action(self, state):
        state = np.reshape(state, [1, 13])  # 13 features do estado
        return np.argmax(self.model.predict(state, verbose=0)[0])
    
    def _update_stats(self, info):
        self.stats["total_foods"] += info["score"] // 10
        if info["score"] > self.stats["highest_score"]:
            self.stats["highest_score"] = info["score"]
        
        reason = info["reason"]
        if reason == "collision":
            self.stats["collisions"]["wall"] += 1
        elif reason == "body":
            self.stats["collisions"]["body"] += 1
        elif reason == "starvation":
            self.stats["collisions"]["starvation"] += 1
        
        self._save_to_csv(info)
        self._render_stats()

    def _render_stats(self):
        if not self.env.visual:
            return
            
        stats_surface = pygame.Surface((300, 150))
        stats_surface.fill(BLACK)
        pygame.draw.rect(stats_surface, WHITE, stats_surface.get_rect(), 2)
        
        font = pygame.font.Font(None, 24)
        texts = [
            f"Highest Score: {self.stats['highest_score']}",
            f"Total Foods: {self.stats['total_foods']}",
            f"Wall Collisions: {self.stats['collisions']['wall']}",
            f"Body Collisions: {self.stats['collisions']['body']}",
            f"Starvations: {self.stats['collisions']['starvation']}"
        ]
        
        for i, text in enumerate(texts):
            text_surface = font.render(text, True, WHITE)
            stats_surface.blit(text_surface, (10, 10 + i * 25))
        
        self.env.screen.blit(stats_surface, (WIDTH - 310, 10))
        pygame.display.flip()

    def _save_to_csv(self, info):
        log_dir = "C:/projects/snake_ai/logs"
        os.makedirs(log_dir, exist_ok=True)
        file_path = os.path.join(log_dir, "play_stats.csv")
        file_exists = os.path.exists(file_path)
        
        with open(file_path, mode="a", newline="") as file:
            writer = csv.writer(file)
            if not file_exists:
                writer.writerow(["timestamp", "score", "reason", "total_foods", "highest_score"])
            
            writer.writerow([
                datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                info["score"],
                info["reason"],
                self.stats["total_foods"],
                self.stats["highest_score"]
            ])

class SnakeGame:
    def __init__(self, visual=True):
        self.visual = visual
        self.screen = None
        self.clock = None
        self.font = None
        if self.visual:
            self._init_pygame()
        self.reset()

    def _init_pygame(self):
        pygame.init()
        self.screen = pygame.display.set_mode((WIDTH, HEIGHT))
        pygame.display.set_caption("Snake AI Player")
        self.clock = pygame.time.Clock()
        self.font = pygame.font.Font(None, 24)
        self.big_font = pygame.font.Font(None, 36)

    def reset(self):
        self.snake = [(WIDTH//2, HEIGHT//2)]
        self.direction = (BLOCK_SIZE, 0)
        self.food = self._generate_food()
        self.score = 0
        self.steps = 0
        self.steps_without_food = 0
        self.game_over = False
        self.prev_food_distance = self._food_distance()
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
        head_x, head_y = self.snake[0]
        food_x, food_y = self.food
        
        return [
            np.clip((food_x - head_x) / WIDTH, -1, 1),
            np.clip((food_y - head_y) / HEIGHT, -1, 1),
            self._wall_danger(head_x - BLOCK_SIZE, head_y),
            self._wall_danger(head_x + BLOCK_SIZE, head_y),
            self._wall_danger(head_x, head_y - BLOCK_SIZE),
            self._wall_danger(head_x, head_y + BLOCK_SIZE),
            self._body_danger(head_x - BLOCK_SIZE, head_y),
            self._body_danger(head_x + BLOCK_SIZE, head_y),
            self._body_danger(head_x, head_y - BLOCK_SIZE),
            self._body_danger(head_x, head_y + BLOCK_SIZE),
            self.direction[0] / BLOCK_SIZE,
            self.direction[1] / BLOCK_SIZE,
            self.steps_without_food / MAX_STEPS_WITHOUT_FOOD
        ]

    def _wall_danger(self, x, y):
        if x < 0 or x >= WIDTH or y < 0 or y >= HEIGHT:
            return 1.0
        return 0.0

    def _body_danger(self, x, y):
        return 1.0 if (x, y) in self.snake[:-1] else 0.0

    def _food_distance(self):
        return abs(self.snake[0][0] - self.food[0]) + abs(self.snake[0][1] - self.food[1])

    def _is_looping(self, new_head):
        if len(self.snake) < 8:
            return False
        last_positions = self.snake[:8]
        return new_head in last_positions

    def step(self, action):
        self.steps += 1
        new_direction = self.direction
        
        if action == 0:
            pass
        elif action == 1:
            new_direction = (-self.direction[1], self.direction[0])
        elif action == 2:
            new_direction = (self.direction[1], -self.direction[0])
        
        if (new_direction[0] + self.direction[0], new_direction[1] + self.direction[1]) != (0, 0):
            self.direction = new_direction

        new_head = (self.snake[0][0] + self.direction[0], 
                    self.snake[0][1] + self.direction[1])
        
        collision = self._check_collision(new_head)
        starvation = self.steps_without_food >= MAX_STEPS_WITHOUT_FOOD
        looping = self._is_looping(new_head)
        
        if collision or starvation or looping:
            self.game_over = True
            return self._get_state(), -10, True, {
                'score': self.score,
                'reason': 'starvation' if starvation else ('looping' if looping else 'collision'),
                'steps': self.steps
            }
        
        self.snake.insert(0, new_head)
        current_food_distance = self._food_distance()
        
        if new_head == self.food:
            self.score += 10
            self.food = self._generate_food()
            self.steps_without_food = 0
            self.prev_food_distance = self._food_distance()
        else:
            self.snake.pop()
            self.steps_without_food += 1
        
        if self.visual:
            self._render()
            self.clock.tick(FPS)
        
        return self._get_state(), 0, self.game_over, {
            'score': self.score,
            'steps': self.steps
        }

    def _check_collision(self, position):
        return (position[0] < 0 or position[0] >= WIDTH or
                position[1] < 0 or position[1] >= HEIGHT or
                position in self.snake[:-1])

    def _render(self):
        self.screen.fill(BLACK)
        
        for x in range(0, WIDTH, BLOCK_SIZE):
            pygame.draw.line(self.screen, GRAY, (x, 0), (x, HEIGHT), 1)
        for y in range(0, HEIGHT, BLOCK_SIZE):
            pygame.draw.line(self.screen, GRAY, (0, y), (WIDTH, y), 1)
        
        pygame.draw.rect(self.screen, RED, (self.food[0], self.food[1], BLOCK_SIZE, BLOCK_SIZE))
        
        for i, segment in enumerate(self.snake):
            color = (0, 255 - int(i * 50 / len(self.snake)), 0)
            pygame.draw.rect(self.screen, color, (segment[0], segment[1], BLOCK_SIZE, BLOCK_SIZE))
        
        score_text = self.font.render(f"Score: {self.score}", True, WHITE)
        self.screen.blit(score_text, (10, 10))
        
        pygame.display.flip()

if __name__ == "__main__":
    import random
    
    # Constante necessária do treinamento
    MAX_STEPS_WITHOUT_FOOD = 1000
    
    # Caminho para o modelo (ajuste conforme necessário)
    MODEL_PATH = "C:/projects/snake_ai/models/snake_ai_ep50.h5"
    
    try:
        player = SnakeAIPlayer(MODEL_PATH)
        player.run()
    except KeyboardInterrupt:
        print("\nJogo encerrado pelo usuário")
    finally:
        pygame.quit()