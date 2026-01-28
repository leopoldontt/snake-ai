# -*- coding: utf-8 -*-

import pygame
import random
from enum import Enum
from collections import namedtuple
import numpy as np

# Importa as configurações do arquivo config.py
from config import (
    WIDTH, HEIGHT, BLOCK_SIZE, FPS,
    BLACK, WHITE, RED, GREEN, GRAY, BLUE
)

# Define uma tupla para representar um ponto no grid (x, y)
Point = namedtuple('Point', 'x, y')

# Enum para as direções, facilita a leitura do código
class Direction(Enum):
    RIGHT = 1
    LEFT = 2
    UP = 3
    DOWN = 4

class SnakeGameEnvironment:
    """
    Classe que encapsula toda a lógica e o ambiente do jogo Snake.
    Pode ser usada tanto para o jogo humano quanto para o treinamento da IA.
    """
    def __init__(self, visual=True):
        self.visual = visual
        self.width = WIDTH
        self.height = HEIGHT
        self.block_size = BLOCK_SIZE

        if self.visual:
            # Inicializa o Pygame se a visualização estiver ativa
            pygame.init()
            self.screen = pygame.display.set_mode((self.width, self.height))
            pygame.display.set_caption('Snake AI v2')
            self.clock = pygame.time.Clock()
            self.font = pygame.font.Font(None, 24)

        # Inicializa o estado do jogo
        self.reset()

    def reset(self):
        """Reseta o jogo para o estado inicial."""
        # Posição inicial da cobra no centro da tela
        self.direction = Direction.RIGHT
        self.head = Point(self.width // 2, self.height // 2)
        self.snake = [self.head,
                      Point(self.head.x - self.block_size, self.head.y),
                      Point(self.head.x - (2 * self.block_size), self.head.y)]

        self.score = 0
        self.food = None
        self._place_food()
        self.frame_iteration = 0 # Usado pela IA para controle de tempo

    def _place_food(self):
        """Posiciona a comida em um local aleatório que não esteja sobre a cobra."""
        while True:
            x = random.randint(0, (self.width - self.block_size) // self.block_size) * self.block_size
            y = random.randint(0, (self.height - self.block_size) // self.block_size) * self.block_size
            self.food = Point(x, y)
            if self.food not in self.snake:
                break

    def play_step(self, action):
        """
        Executa um passo no jogo. Usado principalmente pela IA.
        Retorna: (reward, game_over, score)
        """
        self.frame_iteration += 1

        # Processa eventos do Pygame (como fechar a janela)
        if self.visual:
            for event in pygame.event.get():
                if event.type == pygame.QUIT:
                    pygame.quit()
                    quit()

        # Move a cobra com base na ação recebida
        self._move(action)
        self.snake.insert(0, self.head)

        # Verifica o estado do jogo após o movimento
        reward = 0
        game_over = False
        if self.is_collision() or self.frame_iteration > 100 * len(self.snake):
            # Penaliza se houver colisão ou se a cobra ficar muito tempo sem comer
            game_over = True
            reward = -10
            return reward, game_over, self.score

        # Verifica se a cobra comeu a comida
        if self.head == self.food:
            self.score += 1
            reward = 10
            self._place_food()
        else:
            self.snake.pop() # Remove o último segmento se não comeu

        # Atualiza a tela se a visualização estiver ativa
        if self.visual:
            self._update_ui()
            self.clock.tick(FPS)

        return reward, game_over, self.score

    def is_collision(self, pt=None):
        """Verifica se a cobra colidiu com a parede ou com ela mesma."""
        if pt is None:
            pt = self.head
        # Colisão com a parede
        if pt.x > self.width - self.block_size or pt.x < 0 or pt.y > self.height - self.block_size or pt.y < 0:
            return True
        # Colisão com o próprio corpo
        if pt in self.snake[1:]:
            return True
        return False

    def _update_ui(self):
        """Atualiza e desenha todos os elementos na tela."""
        self.screen.fill(BLACK)

        # Desenha a grade (opcional, mas ajuda na visualização)
        for x in range(0, self.width, self.block_size):
            pygame.draw.line(self.screen, GRAY, (x, 0), (x, self.height))
        for y in range(0, self.height, self.block_size):
            pygame.draw.line(self.screen, GRAY, (0, y), (self.width, y))

        # Desenha a cobra
        for pt in self.snake:
            pygame.draw.rect(self.screen, GREEN, (pt.x, pt.y, self.block_size, self.block_size))

        # Desenha a comida
        pygame.draw.rect(self.screen, RED, (self.food.x, self.food.y, self.block_size, self.block_size))

        # Desenha o score
        text = self.font.render(f"Score: {self.score}", True, WHITE)
        self.screen.blit(text, [10, 10])

        pygame.display.flip()

    def _move(self, action):
        """
        Atualiza a direção da cobra com base na ação.
        Ação é uma lista [1, 0, 0] (frente), [0, 1, 0] (direita), ou [0, 0, 1] (esquerda).
        """
        # [frente, direita, esquerda]
        clockwise = [Direction.RIGHT, Direction.DOWN, Direction.LEFT, Direction.UP]
        idx = clockwise.index(self.direction)

        if np.array_equal(action, [1, 0, 0]):
            new_dir = clockwise[idx] # Sem mudança
        elif np.array_equal(action, [0, 1, 0]):
            next_idx = (idx + 1) % 4
            new_dir = clockwise[next_idx] # Virar à direita
        else: # [0, 0, 1]
            next_idx = (idx - 1) % 4
            new_dir = clockwise[next_idx] # Virar à esquerda

        self.direction = new_dir

        # Atualiza a posição da cabeça
        x = self.head.x
        y = self.head.y
        if self.direction == Direction.RIGHT:
            x += self.block_size
        elif self.direction == Direction.LEFT:
            x -= self.block_size
        elif self.direction == Direction.DOWN:
            y += self.block_size
        elif self.direction == Direction.UP:
            y -= self.block_size

        self.head = Point(x, y)

# Para testar o ambiente de forma isolada
if __name__ == '__main__':
    env = SnakeGameEnvironment()
    # Game loop para teste manual
    while True:
        # Simula uma ação (aqui, apenas para manter o jogo rodando)
        # No jogo humano, a ação viria do teclado.
        # No da IA, viria do agente.
        # Para este teste, vamos apenas assumir que a cobra continua em frente.
        action = [1, 0, 0] # Seguir em frente
        reward, game_over, score = env.play_step(action)

        if game_over:
            print(f'Game Over! Final Score: {score}')
            break

    pygame.quit()
