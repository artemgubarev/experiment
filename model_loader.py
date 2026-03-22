import torch
from transformers import AutoTokenizer, AutoModelForCausalLM
import multiprocessing


def load_model_and_tokenizer(device, model_name, device_id=None):
    """
    Загружает модель и токенизатор
    
    Args:
        device: устройство для загрузки ('cuda:X' или 'cpu')
        model_name: имя модели
        device_id: ID GPU устройства (опционально)
    
    Returns:
        tokenizer, model
    """
    print(f"Загрузка модели {model_name}...")
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    
    if "cuda" in device:
        # Настройка для GPU
        torch.backends.cudnn.benchmark = True
        torch.backends.cudnn.enabled = True
        
        model = AutoModelForCausalLM.from_pretrained(
            model_name,
            torch_dtype=torch.float16,  # Используем float16 для экономии памяти
            device_map=device,
            use_cache=True,
            low_cpu_mem_usage=False
        )
        
        # Показываем информацию о памяти
        if device_id is not None:
            print(f"GPU Memory allocated: {torch.cuda.memory_allocated(device) / 1e9:.2f} GB")
            print(f"GPU Memory reserved: {torch.cuda.memory_reserved(device) / 1e9:.2f} GB")
    else:
        # Настройка для CPU
        torch.set_num_threads(torch.get_num_threads())
        torch.set_num_interop_threads(torch.get_num_threads())
        num_cores = multiprocessing.cpu_count()
        print(f"Number of CPU cores: {num_cores}")
        
        model = AutoModelForCausalLM.from_pretrained(
            model_name,
            torch_dtype=torch.float16,
            device_map=device,
            low_cpu_mem_usage=True,
            use_cache=True,
        )
    
    model.eval()
    print("Модель загружена и готова к работе")
    
    return tokenizer, model


def load_semantic_model(device, model_name):
    """
    Загружает модель для семантического сходства
    
    Args:
        device: устройство для загрузки
        model_name: имя модели
    
    Returns:
        semantic_model
    """
    from sentence_transformers import SentenceTransformer
    
    print("Загрузка модели для семантического сходства...")
    semantic_model = SentenceTransformer(model_name, device=device)
    print("Модель семантического сходства загружена")
    
    return semantic_model