import numpy as np
import random
from collections import deque
from tensorflow.keras.models import Sequential, load_model
from tensorflow.keras.layers import Dense
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.callbacks import TensorBoard
from snake_ai import SnakeAIGame
import pygame
import time
import os
from datetime import datetime

# ========== CONFIGURAÇÕES ATUALIZADAS ==========
EPISODES = 5000
BATCH_SIZE = 64
LEARNING_RATE = 0.0005
EPSILON_DECAY = 0.995
MIN_EPSILON = 0.05
GAMMA = 0.99
MEMORY_SIZE = 50000
UPDATE_TARGET_FREQ = 100
SAVE_INTERVAL = 50
VISUALIZE_INTERVAL = 10

class DQNAgent:
    def __init__(self, state_size, action_size):
        self.state_size = state_size
        self.action_size = action_size
        self.memory = deque(maxlen=MEMORY_SIZE)
        self.epsilon = 1.0
        self.gamma = GAMMA
        self.model = self._build_model()
        self.target_model = self._build_model()
        self.update_target_model()
        
        # Logging
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        self.log_file = open(f"training_log_{timestamp}.csv", "w")
        self.log_file.write("episode,score,epsilon,avg_reward,memory\n")

    def _build_model(self):
        """Rede neural mais profunda"""
        model = Sequential([
            Dense(64, input_dim=self.state_size, activation='relu'),
            Dense(64, activation='relu'),
            Dense(64, activation='relu'),
            Dense(self.action_size, activation='linear')
        ])
        model.compile(loss='mse', optimizer=Adam(learning_rate=LEARNING_RATE))
        return model

    def update_target_model(self):
        self.target_model.set_weights(self.model.get_weights())

    def remember(self, state, action, reward, next_state, done):
        self.memory.append((state, action, reward, next_state, done))

    def act(self, state):
        if np.random.rand() <= self.epsilon:
            return random.randrange(self.action_size)
        state = np.reshape(state, [1, self.state_size])
        act_values = self.model.predict(state, verbose=0)
        return np.argmax(act_values[0])

    def replay(self, batch_size):
        if len(self.memory) < batch_size:
            return False
        
        minibatch = random.sample(self.memory, batch_size)
        states = np.array([i[0] for i in minibatch])
        next_states = np.array([i[3] for i in minibatch])
        
        # Double DQN
        current_q = self.model.predict(states, verbose=0)
        next_q = self.target_model.predict(next_states, verbose=0)
        
        for i, (_, action, reward, _, done) in enumerate(minibatch):
            if done:
                current_q[i][action] = reward
            else:
                current_q[i][action] = reward + self.gamma * np.max(next_q[i])
        
        self.model.fit(states, current_q, batch_size=batch_size, verbose=0)
        
        if self.epsilon > MIN_EPSILON:
            self.epsilon *= EPSILON_DECAY
        
        return True

    def save_model(self, filename):
        self.model.save(filename)
        print(f"Model saved as {filename}")

    def load_model(self, filename):
        self.model = load_model(filename)
        self.update_target_model()
        print(f"Model loaded from {filename}")

    def log_progress(self, episode, score, avg_reward):
        self.log_file.write(
            f"{episode},{score},{self.epsilon:.4f},{avg_reward:.4f},{len(self.memory)}\n"
        )
        self.log_file.flush()

def train():
    os.makedirs("models", exist_ok=True)
    
    env = SnakeAIGame(visual=False)
    state_size = 15  # Atualizado para o novo estado
    action_size = 4
    agent = DQNAgent(state_size, action_size)
    visualize_agent(agent, state_size, 0)  # Teste imediato

for episode in range(1, EPISODES + 1):
    # Carregar modelo existente se disponível
    if os.path.exists("models/latest.h5"):
        agent.load_model("models/latest.h5")
        agent.epsilon = 0.2  # Reset epsilon
    
    try:
        print("Starting training...")
        for episode in range(1, EPISODES + 1):
            state = env.reset()
            total_reward = 0
            steps = 0
            
            while True:
                action = agent.act(state)
                next_state, reward, done, info = env.step(action)
                
                agent.remember(
                    np.reshape(state, [state_size]),
                    action,
                    reward,
                    np.reshape(next_state, [state_size]),
                    done
                )
                
                state = next_state
                total_reward += reward
                steps += 1
                
                if len(agent.memory) > BATCH_SIZE:
                    agent.replay(BATCH_SIZE)
                
                if done:
                    avg_reward = total_reward / steps if steps > 0 else 0
                    agent.log_progress(episode, info['score'], avg_reward)
                    
                    print(f"Ep {episode}/{EPISODES} | "
                          f"Score: {info['score']:3d} | "
                          f"ε: {agent.epsilon:.3f} | "
                          f"Avg R: {avg_reward:.2f} | "
                          f"Mem: {len(agent.memory):5d}")
                    break
            
            if episode % UPDATE_TARGET_FREQ == 0:
                agent.update_target_model()
            
            if episode % VISUALIZE_INTERVAL == 0:
                visualize_agent(agent, state_size, episode)
            
            if episode % SAVE_INTERVAL == 0:
                agent.save_model(f"models/snake_ai_ep{episode}.h5")
                agent.save_model("models/latest.h5")
        
        agent.save_model("models/snake_ai_final.h5")
    
    except KeyboardInterrupt:
        print("\nTraining interrupted")
    finally:
        agent.log_file.close()
        pygame.quit()

def visualize_agent(agent, state_size, episode):
    print("🔍 Iniciando visualização...")  # <-- Adicione esta linha
    env = SnakeAIGame(visual=True)
    state = env.reset()
    done = False
    
    font = pygame.font.Font(None, 36)
    
    while not done:
        state_reshaped = np.reshape(state, [1, state_size])
        q_values = agent.model.predict(state_reshaped, verbose=0)[0]
        action = np.argmax(q_values)
        
        state, _, done, info = env.step(action)
        
        # Display info
        status_surface = pygame.Surface((WIDTH, 60))
        status_surface.fill((0, 0, 0))
        
        # Linha 1: Informações do episódio
        episode_text = (
            f"Ep: {episode} | "
            f"ε: {agent.epsilon:.3f} | "
            f"Score: {info['score']}"
        )
        text1 = font.render(episode_text, True, (255, 255, 255))
        status_surface.blit(text1, (10, 5))
        
        # Linha 2: Q-values
        q_text = "Q-values: " + " | ".join([f"{i}:{q:.2f}" for i, q in enumerate(q_values)])
        text2 = font.render(q_text, True, (255, 255, 255))
        status_surface.blit(text2, (10, 35))
        
        env.screen.blit(status_surface, (0, 0))
        pygame.display.flip()
        
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                pygame.quit()
                return
        
        time.sleep(0.05)
    
    print(f"Visualization - Ep {episode}: Score = {info['score']}")

if __name__ == "__main__":
    train()
