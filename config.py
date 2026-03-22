import torch
import random
import numpy as np

# ============================================================
# ОСНОВНЫЕ ПАРАМЕТРЫ
# ============================================================

# Датасет
N_EXAMPLES = 10
SEED = 42
MAX_CONTEXT_LEN = 1500
MAX_ANSWER_LEN = 100

# Модель
MODEL_NAME = "Qwen/Qwen2.5-1.5B-Instruct"
SEMANTIC_MODEL_NAME = 'intfloat/multilingual-e5-small'
MAX_NEW_TOKENS = 50

# GPU
GPU_DEVICE_ID = 5

# ============================================================
# ГИПЕРПАРАМЕТРЫ ЭКСПЕРИМЕНТОВ
# ============================================================

# --- Self-Reflection ---
SELF_REFLECTION_ENABLED = True
SELF_REFLECTION_ROUNDS = 3  # Сколько раз агент переосмысливает свой ответ
SELF_REFLECTION_STYLES = [0, 1, 2, 3, 4]  # Какие стили промптов тестировать
# Стили: 0=точность, 1=контекст, 2=критика, 3=краткость, 4=детализация

# --- Multi-Agent ---
MULTI_AGENT_ENABLED = True
N_AGENTS = 3  # Количество агентов
N_ROUNDS = 2  # Количество раундов коммуникации
NOISE_LEVELS = [0.2, 0.5, 0.8]  # Уровни шума
NOISE_TYPES = ['additive', 'multiplicative', 'semantic']  # Типы шума

# ============================================================
# АКТИВНЫЕ ЭКСПЕРИМЕНТЫ
# ============================================================
ACTIVE_EXPERIMENTS = [
    'self_reflection',
    'multi_agent',
]

# ============================================================
# ВОСПРОИЗВОДИМОСТЬ
# ============================================================
random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)
if torch.cuda.is_available():
    torch.cuda.manual_seed_all(SEED)

# ============================================================
# УСТРОЙСТВО
# ============================================================
def get_device():
    if torch.cuda.is_available():
        if GPU_DEVICE_ID < torch.cuda.device_count():
            device = f"cuda:{GPU_DEVICE_ID}"
            print(f"Using GPU {GPU_DEVICE_ID}: {torch.cuda.get_device_name(GPU_DEVICE_ID)}")
        else:
            device = "cuda:0"
            print(f"GPU {GPU_DEVICE_ID} not found, using cuda:0")
    else:
        device = "cpu"
        print("CUDA not available, using CPU")
    return device

DEVICE = get_device()

# ============================================================
# СОХРАНЕНИЕ
# ============================================================
RESULTS_DIR = 'results'
SAVE_CSV = True
SAVE_PLOTS = True