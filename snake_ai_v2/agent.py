# -*- coding: utf-8 -*-

import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F
import numpy as np
import random
from collections import deque
import os

# Importa as configurações e hiperparâmetros
from config import (
    STATE_SIZE, ACTION_SIZE, LEARNING_RATE, GAMMA, MEMORY_SIZE, BATCH_SIZE,
    MODELS_PATH
)

class QNetwork(nn.Module):
    """Rede Neural para aproximar a função Q."""
    def __init__(self, input_size, output_size):
        super(QNetwork, self).__init__()
        # Define as camadas da rede neural
        self.layer1 = nn.Linear(input_size, 128)
        self.layer2 = nn.Linear(128, 256)
        self.layer3 = nn.Linear(256, output_size)

    def forward(self, x):
        """Forward pass através da rede."""
        x = F.relu(self.layer1(x))
        x = F.relu(self.layer2(x))
        x = self.layer3(x)
        return x

class Agent:
    """
    O Agente de IA que aprende a jogar Snake usando Deep Q-Learning.
    """
    def __init__(self):
        self.state_size = STATE_SIZE
        self.action_size = ACTION_SIZE
        self.gamma = GAMMA
        self.batch_size = BATCH_SIZE
        self.memory = deque(maxlen=MEMORY_SIZE)

        # Cria a rede principal e a rede alvo (para estabilidade)
        self.policy_net = QNetwork(self.state_size, self.action_size)
        self.target_net = QNetwork(self.state_size, self.action_size)
        self.target_net.load_state_dict(self.policy_net.state_dict())
        self.target_net.eval()  # Modo de avaliação

        # Otimizador e função de perda
        self.optimizer = optim.Adam(self.policy_net.parameters(), lr=LEARNING_RATE)
        self.loss_function = nn.MSELoss()

        self.n_games = 0

    def get_state(self, game):
        """Calcula o estado atual do jogo para a IA."""
        head = game.snake[0]
        p_head = Point(head.x, head.y)

        # Pontos de perigo (adjacentes à cabeça)
        p_left = Point(head.x - game.block_size, head.y)
        p_right = Point(head.x + game.block_size, head.y)
        p_up = Point(head.x, head.y - game.block_size)
        p_down = Point(head.x, head.y + game.block_size)

        # Direção atual (one-hot encoded)
        dir_l = game.direction == Direction.LEFT
        dir_r = game.direction == Direction.RIGHT
        dir_u = game.direction == Direction.UP
        dir_d = game.direction == Direction.DOWN

        # O estado é um vetor de 11 dimensões
        state = [
            # Perigo em frente
            (dir_r and game.is_collision(p_right)) or
            (dir_l and game.is_collision(p_left)) or
            (dir_u and game.is_collision(p_up)) or
            (dir_d and game.is_collision(p_down)),

            # Perigo à direita
            (dir_u and game.is_collision(p_right)) or
            (dir_d and game.is_collision(p_left)) or
            (dir_l and game.is_collision(p_up)) or
            (dir_r and game.is_collision(p_down)),

            # Perigo à esquerda
            (dir_d and game.is_collision(p_right)) or
            (dir_u and game.is_collision(p_left)) or
            (dir_r and game.is_collision(p_up)) or
            (dir_l and game.is_collision(p_down)),

            # Direção do movimento
            dir_l,
            dir_r,
            dir_u,
            dir_d,

            # Posição da comida
            game.food.x < game.head.x,  # Comida à esquerda
            game.food.x > game.head.x,  # Comida à direita
            game.food.y < game.head.y,  # Comida acima
            game.food.y > game.head.y   # Comida abaixo
        ]

        return np.array(state, dtype=int)

    def remember(self, state, action, reward, next_state, done):
        """Armazena a experiência na memória de replay."""
        self.memory.append((state, action, reward, next_state, done))

    def train_long_memory(self):
        """Treina a rede com um lote de experiências da memória."""
        if len(self.memory) > self.batch_size:
            mini_sample = random.sample(self.memory, self.batch_size)
        else:
            mini_sample = self.memory

        states, actions, rewards, next_states, dones = zip(*mini_sample)
        self.train_step(states, actions, rewards, next_states, dones)

    def train_short_memory(self, state, action, reward, next_state, done):
        """Treina a rede com a experiência mais recente."""
        self.train_step(state, action, reward, next_state, done)

    def train_step(self, state, action, reward, next_state, done):
        """Executa um passo de treinamento (cálculo de Q-values e backpropagation)."""
        state = torch.tensor(np.array(state), dtype=torch.float)
        next_state = torch.tensor(np.array(next_state), dtype=torch.float)
        action = torch.tensor(np.array(action), dtype=torch.long)
        reward = torch.tensor(np.array(reward), dtype=torch.float)

        if len(state.shape) == 1:
            # Adiciona uma dimensão para processar um único item
            state = torch.unsqueeze(state, 0)
            next_state = torch.unsqueeze(next_state, 0)
            action = torch.unsqueeze(action, 0)
            reward = torch.unsqueeze(reward, 0)
            done = (done, )

        # 1: Pega os Q-values previstos para o estado atual
        pred = self.policy_net(state)

        target = pred.clone()
        for idx in range(len(done)):
            Q_new = reward[idx]
            if not done[idx]:
                # Fórmula de Bellman: Q_new = r + γ * max(Q(s', a'))
                Q_new = reward[idx] + self.gamma * torch.max(self.target_net(next_state[idx]))

            target[idx][torch.argmax(action[idx]).item()] = Q_new

        # 2: Backpropagation
        self.optimizer.zero_grad()
        loss = self.loss_function(target, pred)
        loss.backward()
        self.optimizer.step()

    def get_action(self, state, epsilon):
        """Decide a próxima ação: exploração (aleatória) ou explotação (usando a rede)."""
        final_action = [0, 0, 0]
        if random.random() < epsilon:
            # Ação aleatória
            move = random.randint(0, 2)
            final_action[move] = 1
        else:
            # Ação baseada na previsão da rede
            state_tensor = torch.tensor(state, dtype=torch.float)
            prediction = self.policy_net(state_tensor)
            move = torch.argmax(prediction).item()
            final_action[move] = 1

        return final_action

    def update_target_network(self):
        """Copia os pesos da policy_net para a target_net."""
        self.target_net.load_state_dict(self.policy_net.state_dict())

    def save_model(self, file_name='model.pth'):
        """Salva o estado do modelo e do otimizador."""
        if not os.path.exists(MODELS_PATH):
            os.makedirs(MODELS_PATH)
        file_path = os.path.join(MODELS_PATH, file_name)
        torch.save({
            'model_state_dict': self.policy_net.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
        }, file_path)

    def load_model(self, file_name='model.pth'):
        """Carrega um modelo salvo."""
        file_path = os.path.join(MODELS_PATH, file_name)
        if os.path.exists(file_path):
            checkpoint = torch.load(file_path)
            self.policy_net.load_state_dict(checkpoint['model_state_dict'])
            self.optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
            self.update_target_network()
            print(f"Modelo '{file_name}' carregado com sucesso.")
        else:
            print(f"Nenhum modelo encontrado em '{file_path}'. Começando do zero.")

# Importações adicionais necessárias para a função get_state
from game_environment import Point, Direction
