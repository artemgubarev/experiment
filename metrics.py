import re
import nltk
import torch


def normalize_text(s):
    """
    Нормализует текст: нижний регистр, удаление пунктуации, лишних пробелов
    
    Args:
        s: входная строка
    
    Returns:
        нормализованная строка
    """
    s = s.lower()
    s = re.sub(r'[^\w\s]', '', s)
    s = re.sub(r'\s+', ' ', s).strip()
    return s


def exact_match(ref, hyp):
    """
    Вычисляет exact match между эталоном и гипотезой
    
    Args:
        ref: эталонный ответ
        hyp: ответ модели
    
    Returns:
        1 если совпадают, иначе 0
    """
    if not hyp or not isinstance(hyp, str) or not hyp.strip():
        return 0
    return int(normalize_text(ref) == normalize_text(hyp))


def f1_score(ref, hyp):
    """
    Вычисляет F1-score между эталоном и гипотезой
    
    Args:
        ref: эталонный ответ
        hyp: ответ модели
    
    Returns:
        F1-score (0-1)
    """
    if not hyp or not isinstance(hyp, str) or not hyp.strip():
        return 0.0
    
    ref_tokens = nltk.word_tokenize(normalize_text(ref))
    hyp_tokens = nltk.word_tokenize(normalize_text(hyp))
    
    if not ref_tokens or not hyp_tokens:
        return 0.0
    
    common = set(ref_tokens) & set(hyp_tokens)
    if not common:
        return 0.0
    
    precision = len(common) / len(hyp_tokens)
    recall = len(common) / len(ref_tokens)
    
    return 2 * (precision * recall) / (precision + recall)


def semantic_similarity(ref, hyp, semantic_model):
    """
    Вычисляет семантическое сходство между эталоном и гипотезой
    
    Args:
        ref: эталонный ответ
        hyp: ответ модели
        semantic_model: модель для вычисления эмбеддингов
    
    Returns:
        косинусное сходство (0-1)
    """
    if not hyp or not isinstance(hyp, str) or not hyp.strip():
        return 0.0
    
    emb_ref = semantic_model.encode(ref, convert_to_tensor=True, normalize_embeddings=True)
    emb_hyp = semantic_model.encode(hyp, convert_to_tensor=True, normalize_embeddings=True)
    
    return torch.dot(emb_ref, emb_hyp).item()