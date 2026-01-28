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
import numpy as np
from datetime import datetime

# Importa as classes e configurações necessárias
from game_environment import SnakeGameEnvironment
from agent import Agent
from config import (
    EPISODES, EPSILON_START, EPSILON_DECAY, EPSILON_MIN,
    UPDATE_TARGET_FREQ, VISUALIZE_FREQ, SAVE_MODEL_FREQ,
    LOGS_PATH, MODELS_PATH
)

# Importações para visualização (opcional, mas útil)
import matplotlib.pyplot as plt
from IPython import display

plt.ion() # Ativa o modo interativo do Matplotlib

def plot(scores, mean_scores):
    """Função para plotar o progresso do treinamento.""" 
    display.clear_output(wait=True)
    display.display(plt.gcf())
    plt.clf()
    plt.title('Treinamento em Andamento...')
    plt.xlabel('Número de Episódios')
    plt.ylabel('Score')
    plt.plot(scores)
    plt.plot(mean_scores)
    plt.ylim(ymin=0)
    plt.text(len(scores)-1, scores[-1], str(scores[-1]))
    plt.text(len(mean_scores)-1, mean_scores[-1], str(mean_scores[-1]))
    plt.show(block=False)
    plt.pause(.1)

def train():
    """Função principal para orquestrar o treinamento do agente."""
    # Listas para acompanhar o progresso
    plot_scores = []
    plot_mean_scores = []
    total_score = 0
    record_score = 0

    # Inicializa o agente e o ambiente
    agent = Agent()
    game = SnakeGameEnvironment(visual=False) # Treinamento sem visualização para máxima velocidade

    # Carrega um modelo existente, se houver
    # agent.load_model("model_1000.pth")

    epsilon = EPSILON_START

    print("Iniciando o treinamento... Pressione Ctrl+C para parar.")

    try:
        for episode in range(1, EPISODES + 1):
            # Reseta o ambiente para um novo episódio
            state = agent.get_state(game)
            game.reset()
            done = False

            while not done:
                # 1. O agente escolhe uma ação (exploração vs. explotação)
                action = agent.get_action(state, epsilon)

                # 2. O ambiente executa a ação e retorna o resultado
                reward, done, score = game.play_step(action)
                next_state = agent.get_state(game)

                # 3. O agente treina com a experiência recente (memória curta)
                agent.train_short_memory(state, action, reward, next_state, done)

                # 4. Armazena a experiência na memória de longo prazo
                agent.remember(state, action, reward, next_state, done)

                state = next_state

                if done:
                    # 5. Treina com um lote de experiências da memória (memória longa)
                    agent.train_long_memory()

                    # Atualiza o recorde
                    if score > record_score:
                        record_score = score
                        agent.save_model(f'best_model.pth')

                    # Atualiza Epsilon
                    epsilon = max(EPSILON_MIN, epsilon * EPSILON_DECAY)

                    # Log e plot
                    plot_scores.append(score)
                    total_score += score
                    mean_score = total_score / episode
                    plot_mean_scores.append(mean_score)
                    plot(plot_scores, plot_mean_scores)

                    print(f"Episódio {episode}/{EPISODES} | Score: {score} | Recorde: {record_score} | Epsilon: {epsilon:.4f}")

            # Atualiza a rede alvo periodicamente
            if episode % UPDATE_TARGET_FREQ == 0:
                agent.update_target_network()
                print(f"Rede Alvo atualizada no episódio {episode}")

            # Salva o modelo periodicamente
            if episode % SAVE_MODEL_FREQ == 0:
                agent.save_model(f'model_{episode}.pth')

    except KeyboardInterrupt:
        print("\n🛑 Treinamento interrompido pelo usuário.")
    finally:
        # Salva o modelo final ao terminar ou interromper
        agent.save_model(f'final_model_{datetime.now().strftime("%Y%m%d-%H%M")}.pth')
        print("Modelo final salvo.")

if __name__ == '__main__':
    train()