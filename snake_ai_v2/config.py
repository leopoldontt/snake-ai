# -*- coding: utf-8 -*-

# =============================================================================
# CONFIGURAÇÕES GERAIS DO JOGO
# =============================================================================
# Dimensões da tela
WIDTH = 600
HEIGHT = 480
# Tamanho de cada bloco da cobra e da comida
BLOCK_SIZE = 20
# Velocidade do jogo (Frames Per Second)
# Usado no modo de jogo humano e na visualização do agente
FPS = 15

# Cores (RGB)
BLACK = (0, 0, 0)
WHITE = (255, 255, 255)
RED = (255, 0, 0)
GREEN = (0, 255, 0)
BLUE = (0, 0, 255)
GRAY = (128, 128, 128)


# =============================================================================
# HIPERPARÂMETROS DO AGENTE E TREINAMENTO (Deep Q-Learning)
# =============================================================================
# --- Estrutura da Rede Neural ---
# O tamanho do estado (state) que a IA recebe como entrada.
# 1. Posição relativa da comida (x, y)
# 2. Perigo de colisão imediato (frente, esquerda, direita)
# 3. Direção atual da cobra (one-hot encoded: Norte, Sul, Leste, Oeste)
STATE_SIZE = 3 + 4 + 4  # Total de 11 características (Perigo (3) + Direção (4) + Comida (4))
# O número de ações que a IA pode tomar.
# 0: Seguir em frente
# 1: Virar à esquerda
# 2: Virar à direita
ACTION_SIZE = 3

# --- Parâmetros de Treinamento ---
# Número total de "partidas" (episódios) que a IA jogará para aprender.
EPISODES = 5000
# Tamanho do lote (batch) de experiências passadas que usamos para treinar a rede a cada passo.
BATCH_SIZE = 128
# Taxa de aprendizado (learning rate) do otimizador Adam. Controla o tamanho dos ajustes nos pesos da rede.
LEARNING_RATE = 0.001

# --- Parâmetros de Exploração (Epsilon-Greedy) ---
# Valor inicial de epsilon. 1.0 significa 100% de ações aleatórias no início.
EPSILON_START = 1.0
# Fator de decaimento de epsilon. A cada episódio, epsilon é multiplicado por este valor.
EPSILON_DECAY = 0.995
# Valor mínimo de epsilon. Garante que a IA sempre tenha uma pequena chance de explorar.
EPSILON_MIN = 0.01

# --- Parâmetros do Q-Learning ---
# Fator de desconto (gamma). Valoriza mais as recompensas imediatas (valor baixo) ou futuras (valor alto).
GAMMA = 0.99
# Capacidade da memória de replay. Quantas experiências (estado, ação, recompensa, ...) armazenamos.
MEMORY_SIZE = 100_000
# Frequência (em episódios) para atualizar a "target network". Estabiliza o treinamento.
UPDATE_TARGET_FREQ = 5

# --- Recompensas ---
# Recompensa por comer a comida.
REWARD_FOOD = 10.0
# Penalidade por colidir (morrer).
REWARD_DEAD = -10.0
# Pequena penalidade por cada passo dado. Incentiva a IA a buscar a comida mais rapidamente.
REWARD_STEP = -0.01
# Recompensa por se aproximar da comida.
REWARD_CLOSER = 0.1
# Penalidade por se afastar da comida.
REWARD_FARTHER = -0.2

# --- Parâmetros de Salvamento e Visualização ---
# Frequência (em episódios) para salvar o modelo da IA.
SAVE_MODEL_FREQ = 100
# Frequência (em episódios) para rodar uma partida com visualização e avaliar o progresso.
VISUALIZE_FREQ = 20
# Caminho para salvar os modelos
MODELS_PATH = "C:/projects/snake_ai/snake_ai_v2/models/"
# Caminho para salvar os logs
LOGS_PATH = "C:/projects/snake_ai/snake_ai_v2/logs/"
