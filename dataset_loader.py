from datasets import load_dataset
from config import N_EXAMPLES, SEED, MAX_CONTEXT_LEN, MAX_ANSWER_LEN


def load_and_filter_dataset():
    """
    Загружает и фильтрует датасет SberQuAD
    
    Returns:
        list: список примеров
    """
    print("Загрузка датасета SberQuAD...")
    dataset = load_dataset("kuznetsoffandrey/sberquad", split="train")
    
    def filter_example(example):
        context = example['context']
        answer = example['answers']['text'][0] if example['answers']['text'] else ''
        return len(context) < MAX_CONTEXT_LEN and len(answer) < MAX_ANSWER_LEN and len(answer) > 0
    
    # Применяем фильтр, перемешиваем и берём N_EXAMPLES
    filtered_dataset = dataset.filter(filter_example)
    num_examples = min(N_EXAMPLES, len(filtered_dataset))
    filtered_dataset = filtered_dataset.shuffle(seed=SEED).select(range(num_examples))
    examples = list(filtered_dataset)
    
    print(f"Используется {len(examples)} примеров.")
    return examples