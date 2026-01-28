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


import torch
import time

# Importa as classes e configurações necessárias
from game_environment import SnakeGameEnvironment
from agent import Agent
from config import FPS

def play(model_name="best_model.pth"):
    """
    Função para carregar um modelo treinado e assistir a IA jogar.
    """
    # Inicializa o agente e o ambiente com visualização
    agent = Agent()
    game = SnakeGameEnvironment(visual=True)

    # Carrega o modelo treinado
    try:
        agent.load_model(model_name)
    except FileNotFoundError:
        print(f"Erro: Arquivo de modelo 'C:\projects\snake_ai\snake_ai_v2\models\{model_name}' não encontrado.")
        print("Por favor, treine um modelo primeiro usando 'train.py'.")
        return

    # Coloca o modelo em modo de avaliação (desativa o dropout, etc.)
    agent.policy_net.eval()

    print(f"🤖 Assistindo ao agente jogar com o modelo '{model_name}'. Pressione Ctrl+C para sair.")

    record_score = 0

    try:
        while True:
            # Reseta o ambiente para um novo jogo
            state = agent.get_state(game)
            game.reset()
            done = False

            while not done:
                # O agente escolhe a melhor ação (sem exploração)
                action = agent.get_action(state, epsilon=0) # Epsilon = 0 para não haver ações aleatórias

                # O ambiente executa a ação
                _, done, score = game.play_step(action)
                next_state = agent.get_state(game)

                state = next_state

                # Atualiza o recorde, se necessário
                if score > record_score:
                    record_score = score

                # Controla a velocidade da visualização
                time.sleep(1 / FPS)

            print(f"Fim de jogo! Score: {score} | Recorde da sessão: {record_score}")
            time.sleep(1) # Pausa antes de começar o próximo jogo

    except KeyboardInterrupt:
        print("\n👋 Sessão de visualização encerrada.")

if __name__ == '__main__':
    # Você pode especificar um nome de modelo diferente aqui, se desejar
    # Ex: play("model_1000.pth")
    play()