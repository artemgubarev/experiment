import random

SEMANTIC_REPLACEMENTS = [
    "стол", "стул", "дом", "улица", "человек", "женщина", "ребёнок", "день", "ночь",
    "большой", "маленький", "хороший", "плохой", "говорить", "думать", "идти", "стоять",
    "книга", "вода", "огонь", "земля", "воздух", "солнце", "луна", "звезда"
]


def additive_noise(text, level, seed=None):
    """
    Добавляет случайные символы в текст
    
    Args:
        text: исходный текст
        level: уровень шума (0-1)
        seed: seed для воспроизводимости
    
    Returns:
        зашумленный текст
    """
    if seed is not None:
        random.seed(seed)
    chars = list(text)
    num_insert = int(len(chars) * level)
    for _ in range(num_insert):
        pos = random.randint(0, len(chars))
        chars.insert(pos, random.choice("abcdefghijklmnopqrstuvwxyz "))
    return ''.join(chars)


def multiplicative_noise(text, level, seed=None):
    """
    Дублирует случайные символы в тексте
    
    Args:
        text: исходный текст
        level: уровень шума (0-1)
        seed: seed для воспроизводимости
    
    Returns:
        зашумленный текст
    """
    if seed is not None:
        random.seed(seed)
    chars = list(text)
    num_duplicate = int(len(chars) * level)
    for _ in range(num_duplicate):
        pos = random.randint(0, len(chars)-1)
        chars.insert(pos, chars[pos])
    return ''.join(chars)


def semantic_noise(text, level, seed=None):
    """
    Заменяет слова на семантически похожие
    
    Args:
        text: исходный текст
        level: уровень шума (0-1)
        seed: seed для воспроизводимости
    
    Returns:
        зашумленный текст
    """
    if seed is not None:
        random.seed(seed)
    words = text.split()
    if not words:
        return text
    num_replace = max(1, int(len(words) * level))
    indices = random.sample(range(len(words)), min(num_replace, len(words)))
    for i in indices:
        words[i] = random.choice(SEMANTIC_REPLACEMENTS)
    return ' '.join(words)


def get_noise_function(noise_type, level):
    """
    Возвращает функцию шума с фиксированным уровнем
    
    Args:
        noise_type: тип шума
        level: уровень шума
    
    Returns:
        функция шума
    """
    if noise_type == 'additive':
        return lambda text, seed: additive_noise(text, level, seed)
    elif noise_type == 'multiplicative':
        return lambda text, seed: multiplicative_noise(text, level, seed)
    else:
        return lambda text, seed: semantic_noise(text, level, seed)