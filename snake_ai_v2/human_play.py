# -*- coding: utf-8 -*-

# --- Bloco de Logging Universal ---
import sys
import os
from datetime import datetime

# Garante que o 'debug.txt' seja criado no diretório do script
log_dir = os.path.dirname(os.path.abspath(__file__))
log_file_path = os.path.join(log_dir, 'debug.txt')

class Tee(object):
    def __init__(self, *files):
        self.files = files
    def write(self, obj):
        for f in self.files:
            f.write(obj)
            f.flush()
    def flush(self):
        for f in self.files:
            f.flush()

try:
    log_file = open(log_file_path, 'w', encoding='utf-8')
    # Redireciona stdout e stderr
    sys.stdout = Tee(sys.stdout, log_file)
    sys.stderr = sys.stdout # Redireciona stderr para o mesmo manipulador
    print(f"--- Log de execução iniciado em: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')} ---")
    print(f"--- Salvando log em: {log_file_path} ---\n")
except Exception as e:
    print(f"Erro ao configurar o logging: {e}", file=sys.__stderr__)
# --- Fim do Bloco de Logging ---


import pygame
import sys

# Importa o ambiente do jogo e as configurações
from game_environment import SnakeGameEnvironment, Direction, Point
from config import FPS, WHITE, RED, BLACK

def human_play():
    """
    Função para permitir que um jogador humano controle a cobra.
    """
    # Inicializa o ambiente com visualização
    game = SnakeGameEnvironment(visual=True)

    print("Jogo da Cobrinha - Modo Humano")
    print("Use as setas do teclado para mover. Pressione ESC para sair.")

    # Loop principal do jogo
    while True:
        # Captura de eventos do teclado
        action = None
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                pygame.quit()
                sys.exit()
            if event.type == pygame.KEYDOWN:
                if event.key == pygame.K_LEFT and game.direction != Direction.RIGHT:
                    game.direction = Direction.LEFT
                elif event.key == pygame.K_RIGHT and game.direction != Direction.LEFT:
                    game.direction = Direction.RIGHT
                elif event.key == pygame.K_UP and game.direction != Direction.DOWN:
                    game.direction = Direction.UP
                elif event.key == pygame.K_DOWN and game.direction != Direction.UP:
                    game.direction = Direction.DOWN
                elif event.key == pygame.K_ESCAPE:
                    pygame.quit()
                    sys.exit()

        # Move a cobra na direção atual
        # No modo humano, a "ação" é simplesmente a direção atual
        # Para encaixar no método play_step, precisamos converter a direção para o formato de ação
        # que a IA usa. Neste caso, vamos chamar um método de movimento mais direto.

        # Move a cobra um passo na direção atual
        game._move_human()
        game.snake.insert(0, game.head)

        # Verifica o estado do jogo
        game_over = False
        if game.is_collision():
            game_over = True

        if game_over:
            # Exibe a tela de Game Over
            font = pygame.font.Font(None, 64)
            text = font.render("GAME OVER", True, RED)
            text_rect = text.get_rect(center=(game.width/2, game.height/2 - 50))
            game.screen.blit(text, text_rect)

            score_text = font.render(f"Score: {game.score}", True, WHITE)
            score_rect = score_text.get_rect(center=(game.width/2, game.height/2 + 20))
            game.screen.blit(score_text, score_rect)

            pygame.display.flip()
            pygame.time.wait(2000) # Espera 2 segundos
            game.reset()

        # Verifica se comeu a comida
        if game.head == game.food:
            game.score += 1
            game._place_food()
        else:
            game.snake.pop()

        # Atualiza a UI
        game._update_ui()
        game.clock.tick(FPS)

# Adiciona um método de movimento específico para o jogador humano no ambiente
def _move_human(self):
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

# Adiciona o novo método à classe do ambiente dinamicamente
# Isso é um pouco de "macacada" (monkey-patching), mas evita ter que criar uma classe separada
SnakeGameEnvironment._move_human = _move_human

if __name__ == '__main__':
    human_play()