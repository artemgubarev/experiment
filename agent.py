import torch


class Agent:
    """Класс для управления агентами"""
    
    def __init__(self, model, tokenizer, device):
        self.model = model
        self.tokenizer = tokenizer
        self.device = device
    
    def generate_response(self, prompt, max_new_tokens=50):
        """
        Генерирует ответ для одного промпта
        
        Args:
            prompt: промпт
            max_new_tokens: максимальное количество новых токенов
        
        Returns:
            строка ответа
        """
        inputs = self.tokenizer(prompt, return_tensors="pt", truncation=True).to(self.device)
        
        with torch.no_grad():
            outputs = self.model.generate(
                **inputs,
                max_new_tokens=max_new_tokens,
                do_sample=False,
                pad_token_id=self.tokenizer.eos_token_id,
                num_beams=1,
                use_cache=True
            )
        
        response = self.tokenizer.decode(outputs[0], skip_special_tokens=True)
        
        if response.startswith(prompt):
            response = response[len(prompt):].strip()
        
        # Обрезаем до первой точки или новой строки
        response = response.split('\n')[0].strip()
        if '.' in response:
            response = response.split('.')[0].strip() + '.'
        
        return response