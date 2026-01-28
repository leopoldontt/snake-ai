"""
Snake AI Trainer - Versão com Visualização Automática
"""

import pygame
import random
import numpy as np
from collections import deque
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense
from tensorflow.keras.optimizers import Adam
import os
import csv
from tensorflow.keras.callbacks import ModelCheckpoint
import time

# ========== CONFIGURAÇÕES ==========
WIDTH, HEIGHT = 600, 400
BLOCK_SIZE = 20
FPS = 30
MAX_STEPS_WITHOUT_FOOD = 500

# Cores
BLACK = (0, 0, 0)
GREEN = (0, 255, 0)
RED = (255, 0, 0)
WHITE = (255, 255, 255)
GRAY = (100, 100, 100)
BLUE = (0, 0, 255)

# ========== PARÂMETROS DA IA ==========
EPISODES = 1000
BATCH_SIZE = 128
LEARNING_RATE = 0.002
EPSILON_DECAY = 0.995
MIN_EPSILON = 0.05
GAMMA = 0.95
MEMORY_SIZE = 50000
SAVE_INTERVAL = 50
STATE_SIZE = 6

class SnakeAIGame:
    def __init__(self, visual=True):  # Visualização ativada por padrão
        self.visual = visual
        self.screen = None
        self.clock = None
        self.font = None
        self.big_font = None
        self.current_agent = None
        if self.visual:
            self._init_pygame()
        self.reset()

    def _init_pygame(self):
        pygame.init()
        self.screen = pygame.display.set_mode((WIDTH, HEIGHT))
        pygame.display.set_caption("Snake AI Trainer")
        self.clock = pygame.time.Clock()
        self.font = pygame.font.SysFont('Arial', 16)
        self.big_font = pygame.font.SysFont('Arial', 24)

    def set_agent(self, agent):
        self.current_agent = agent

    def reset(self):
        self.snake = [(WIDTH//2, HEIGHT//2)]
        self.direction = (BLOCK_SIZE, 0)
        self.food = self._generate_food()
        self.score = 0
        self.steps = 0
        self.steps_without_food = 0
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
        head_x, head_y = self.snake[0]
        food_x, food_y = self.food
        
        return [
            np.clip((food_x - head_x) / WIDTH, -1, 1),
            np.clip((food_y - head_y) / HEIGHT, -1, 1),
            self._wall_danger(head_x + self.direction[0], head_y + self.direction[1]),
            self._body_danger(head_x + self.direction[0], head_y + self.direction[1]),
            self.direction[0] / BLOCK_SIZE,
            self.direction[1] / BLOCK_SIZE
        ]

    def _wall_danger(self, x, y):
        return 1.0 if x < 0 or x >= WIDTH or y < 0 or y >= HEIGHT else 0.0

    def _body_danger(self, x, y):
        return 1.0 if (x, y) in self.snake[:-1] else 0.0

    def step(self, action):
        self.steps += 1
        
        if action == 1:
            new_dir = (-self.direction[1], self.direction[0])
        elif action == 2:
            new_dir = (self.direction[1], -self.direction[0])
        else:
            new_dir = self.direction
            
        if (new_dir[0] + self.direction[0], new_dir[1] + self.direction[1]) != (0, 0):
            self.direction = new_dir

        new_head = (self.snake[0][0] + self.direction[0], 
                    self.snake[0][1] + self.direction[1])
        
        if (new_head[0] < 0 or new_head[0] >= WIDTH or
            new_head[1] < 0 or new_head[1] >= HEIGHT or
            new_head in self.snake[:-1] or
            self.steps_without_food >= MAX_STEPS_WITHOUT_FOOD):
            
            self.game_over = True
            return self._get_state(), -10, True, {'score': self.score, 'reason': 'collision'}
        
        self.snake.insert(0, new_head)
        
        if new_head == self.food:
            self.score += 10
            self.food = self._generate_food()
            self.steps_without_food = 0
            reward = 10.0
        else:
            self.snake.pop()
            self.steps_without_food += 1
            reward = -0.1
        
        if self.visual:
            self._render()
            self.clock.tick(FPS)
        
        return self._get_state(), reward, self.game_over, {'score': self.score}

    def _render(self):
        self.screen.fill(BLACK)
        
        # Desenha grade
        for x in range(0, WIDTH, BLOCK_SIZE):
            pygame.draw.line(self.screen, GRAY, (x, 0), (x, HEIGHT), 1)
        for y in range(0, HEIGHT, BLOCK_SIZE):
            pygame.draw.line(self.screen, GRAY, (0, y), (WIDTH, y), 1)
        
        # Desenha comida
        pygame.draw.rect(self.screen, RED, (self.food[0], self.food[1], BLOCK_SIZE, BLOCK_SIZE))
        
        # Desenha cobra
        for i, segment in enumerate(self.snake):
            color = (0, 255 - int(i * 50 / len(self.snake)), 0)
            pygame.draw.rect(self.screen, color, (segment[0], segment[1], BLOCK_SIZE, BLOCK_SIZE))
        
        # Painel de informações
        info_panel = pygame.Surface((WIDTH, 60))
        info_panel.fill(BLACK)
        pygame.draw.rect(info_panel, WHITE, info_panel.get_rect(), 2)
        
        if self.current_agent:
            info_text = [
                f"Episódio: {train.current_episode}/{EPISODES}",
                f"Score: {self.score}",
                f"ε: {self.current_agent.epsilon:.3f}",
                f"Memória: {len(self.current_agent.memory)}/{MEMORY_SIZE}"
            ]
            
            for i, text in enumerate(info_text):
                text_surface = self.font.render(text, True, WHITE)
                info_panel.blit(text_surface, (10, 10 + i * 15))
        
        self.screen.blit(info_panel, (0, HEIGHT - 60))
        pygame.display.flip()

class DQNAgent:
    def __init__(self, state_size, action_size):
        self.state_size = state_size
        self.action_size = action_size
        self.memory = deque(maxlen=MEMORY_SIZE)
        self.epsilon = 1.0
        self.gamma = GAMMA
        self.model = self._build_model()
        
        # Configuração para salvar os melhores modelos
        os.makedirs('models', exist_ok=True)
        self.checkpoint = ModelCheckpoint(
            'models/best_model.h5',
            monitor='score',
            save_best_only=True,
            mode='max'
        )
        
        # Configuração do log
        self.log_file = open('training_log.csv', 'w')
        self.log_writer = csv.writer(self.log_file)
        self.log_writer.writerow(['episode', 'score', 'epsilon', 'steps', 'timestamp'])

    def _build_model(self):
        model = Sequential([
            Dense(64, input_dim=self.state_size, activation='relu'),
            Dense(32, activation='relu'),
            Dense(self.action_size, activation='linear')
        ])
        model.compile(loss='huber', optimizer=Adam(learning_rate=LEARNING_RATE))
        return model

    def remember(self, state, action, reward, next_state, done):
        self.memory.append((state, action, reward, next_state, done))

    def act(self, state):
        if np.random.rand() <= self.epsilon:
            return random.randrange(self.action_size)
        state = np.reshape(state, [1, self.state_size])
        return np.argmax(self.model.predict(state, verbose=0)[0])

    def replay(self, batch_size):
        if len(self.memory) < batch_size:
            return
            
        minibatch = random.sample(self.memory, batch_size)
        states = np.array([x[0] for x in minibatch])
        next_states = np.array([x[3] for x in minibatch])
        
        q_values = self.model.predict(states, verbose=0)
        next_q = self.model.predict(next_states, verbose=0)
        
        for i, (_, action, reward, _, done) in enumerate(minibatch):
            q_values[i][action] = reward if done else reward + self.gamma * np.max(next_q[i])
        
        self.model.fit(states, q_values, batch_size=batch_size, verbose=0)
        
        if self.epsilon > MIN_EPSILON:
            self.epsilon *= EPSILON_DECAY

    def save_model(self, filename):
        self.model.save(filename)

    def log_progress(self, episode, score, steps):
        self.log_writer.writerow([
            episode, 
            score, 
            self.epsilon, 
            steps,
            time.strftime("%Y-%m-%d %H:%M:%S")
        ])
        self.log_file.flush()

def train():
    # Inicializa ambiente com visualização ativada
    env = SnakeAIGame(visual=True)
    agent = DQNAgent(STATE_SIZE, 3)
    env.set_agent(agent)
    
    train.current_episode = 0
    
    try:
        print("🚀 Iniciando treinamento com visualização...")
        
        for episode in range(1, EPISODES + 1):
            train.current_episode = episode
            state = env.reset()
            total_reward = 0
            
            while True:
                for event in pygame.event.get():
                    if event.type == pygame.QUIT:
                        pygame.quit()
                        return
                
                action = agent.act(state)
                next_state, reward, done, info = env.step(action)
                
                agent.remember(state, action, reward, next_state, done)
                state = next_state
                total_reward += reward
                
                if len(agent.memory) > BATCH_SIZE:
                    agent.replay(BATCH_SIZE)
                
                if done:
                    agent.log_progress(episode, info['score'], info.get('steps', 0))
                    
                    # Atualiza a tela mesmo quando o jogo termina
                    if env.visual:
                        env._render()
                        pygame.display.flip()
                    
                    print(f"Episódio: {episode:4d} | Score: {info['score']:3d} | ε: {agent.epsilon:.3f}")
                    break
            
            if episode % SAVE_INTERVAL == 0:
                agent.save_model(f"models/snake_ai_ep{episode}.h5")
        
        agent.save_model("models/snake_ai_final.h5")
        print("✅ Treinamento concluído!")
    
    except KeyboardInterrupt:
        print("\n⚠️ Treinamento interrompido pelo usuário")
    finally:
        agent.log_file.close()
        pygame.quit()

if __name__ == "__main__":
    train()
