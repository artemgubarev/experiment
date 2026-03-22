import time
import torch
import pandas as pd
from tqdm import tqdm
from datetime import datetime

from config import *
from model_loader import load_model_and_tokenizer, load_semantic_model
from dataset_loader import load_and_filter_dataset
from noise_functions import get_noise_function
from prompts import initial_prompt, self_reflection_prompt, refinement_prompt
from agent import Agent
from metrics import exact_match, f1_score, semantic_similarity
from visualization import ExperimentVisualizer
       
class ExperimentRunner:
    def __init__(self, verbose=True):
        self.verbose = verbose
        self.semantic_model = None
        self.agent = None
        self.examples = None
        
    def initialize(self):
        """Инициализация"""
        if self.verbose:
            print(f"\n{'='*80}")
            print(f"ИНИЦИАЛИЗАЦИЯ ЭКСПЕРИМЕНТА")
            print(f"{'='*80}")
        
        self._setup_seed(SEED)
        device = self._setup_device(GPU_DEVICE_ID)
        
        if self.verbose:
            print("\nЗагрузка моделей...")
        
        tokenizer, model = load_model_and_tokenizer(device, MODEL_NAME, GPU_DEVICE_ID)
        self.semantic_model = load_semantic_model(device, SEMANTIC_MODEL_NAME)
        self.agent = Agent(model, tokenizer, device)
        self.examples = load_and_filter_dataset()
        
        if self.verbose:
            print(f"\nИнициализация завершена")
            print(f"  Примеров: {len(self.examples)}")
            print(f"  Устройство: {device}")
        
        return device
    
    
    def _prepare_self_reflection_for_vis(self, results):
        """
        Подготавливает данные self-reflection для визуализации
        """
        data = []
    
        for result in results:
            # Получаем метрики для первого и последнего раунда
            em_first = result['em_rounds'][0]
            em_last = result['em_rounds'][-1]
            f1_first = result['f1_rounds'][0]
            f1_last = result['f1_rounds'][-1]
            sem_first = result['sem_rounds'][0]
            sem_last = result['sem_rounds'][-1]
        
            data.append({
                'example_id': result['example_id'],
                'style_idx': result['style_idx'],
                'true_answer': result['true_answer'],
                'first_answer': result['answers'][0],
                'last_answer': result['answers'][-1],
                'em_first': em_first,
                'em_last': em_last,
                'f1_first': f1_first,
                'f1_last': f1_last,
                'sem_first': sem_first,
                'sem_last': sem_last,
                'improvement_em': em_last - em_first,
                'improvement_f1': f1_last - f1_first,
                'improvement_sem': sem_last - sem_first
            })
    
        return pd.DataFrame(data)
    
    def run_self_reflection_experiment(self):
        """Эксперимент с саморефлексией"""
        if self.verbose:
            print(f"\n{'='*80}")
            print(f"ЭКСПЕРИМЕНТ: САМОРЕФЛЕКСИЯ")
            print(f"  Раундов: {SELF_REFLECTION_ROUNDS}")
            print(f"  Стилей промптов: {len(SELF_REFLECTION_STYLES)}")
            print(f"{'='*80}")
        
        results = []
        
        for style_idx in SELF_REFLECTION_STYLES:
            if self.verbose:
                print(f"\n--- Стиль промпта {style_idx} ---")
            
            for idx, example in enumerate(tqdm(self.examples, desc=f"Style {style_idx}")):
                result = self._process_self_reflection(example, idx, style_idx)
                results.append(result)
        
        df_for_vis = self._prepare_self_reflection_for_vis(results)
        
        if self.verbose:
            self._print_self_reflection_stats(df_for_vis)
        
        if SAVE_CSV:
            df_for_vis.to_csv(f'{RESULTS_DIR}/self_reflection_results.csv', index=False, encoding='utf-8')
            visualizer = ExperimentVisualizer(results_dir=RESULTS_DIR)
            visualizer.plot_self_reflection_full_analysis(df_for_vis)
        
        return df_for_vis, results
    
    # def run_multi_agent_experiment(self):
    #     """Мультиагентный эксперимент"""
    #     if self.verbose:
    #         print(f"\n{'='*80}")
    #         print(f"ЭКСПЕРИМЕНТ: МУЛЬТИАГЕНТ")
    #         print(f"  Агентов: {N_AGENTS}")
    #         print(f"  Раундов: {N_ROUNDS}")
    #         print(f"  Типов шума: {len(NOISE_TYPES)}")
    #         print(f"  Уровней шума: {len(NOISE_LEVELS)}")
    #         print(f"{'='*80}")
        
    #     results = []
        
    #     for level in NOISE_LEVELS:
    #         for noise_type in NOISE_TYPES:
    #             if self.verbose:
    #                 print(f"\n--- Шум: {noise_type}, уровень {level} ---")
                
    #             noise_func = get_noise_function(noise_type, level)
                
    #             for idx, example in enumerate(tqdm(self.examples, desc=f"{noise_type}_{level}")):
    #                 result = self._process_multi_agent(example, idx, level, noise_type, noise_func)
    #                 results.append(result)
        
    #     # Разворачиваем результаты
    #     flat_results = []
    #     for agent_result in results:
    #         flat_results.extend(agent_result)
        
    #     df = pd.DataFrame(flat_results)
        
    #     if self.verbose:
    #         self._print_multi_agent_stats(df)
        
    #     if SAVE_CSV:
    #         df.to_csv(f'{RESULTS_DIR}/multi_agent_results.csv', index=False, encoding='utf-8')
        
    #     return df, results
    
    
    def run_multi_agent_experiment(self, noise_type=None, noise_level=None):
        if noise_type is None:
            noise_type = NOISE_TYPES[0] if NOISE_TYPES else 'additive'
        if noise_level is None:
            noise_level = NOISE_LEVELS[0] if NOISE_LEVELS else 0.2
    
        if self.verbose:
            print(f"\n{'='*80}")
            print(f"ЭКСПЕРИМЕНТ: МУЛЬТИАГЕНТ")
            print(f"  Агентов: {N_AGENTS}")
            print(f"  Раундов: {N_ROUNDS}")
            print(f"  Тип шума: {noise_type}")
            print(f"  Уровень шума: {noise_level}")
            print(f"{'='*80}")
    
        results = []
    
        noise_func = get_noise_function(noise_type, noise_level)
    
        if self.verbose:
            print(f"\n--- Шум: {noise_type}, уровень {noise_level} ---")
    
        for idx, example in enumerate(tqdm(self.examples, desc=f"Processing")):
            result = self._process_multi_agent(example, idx, noise_level, noise_type, noise_func)
            results.append(result)
    
        flat_results = []
        for agent_result in results:
            flat_results.extend(agent_result)
    
        df = pd.DataFrame(flat_results)
    
        if self.verbose:
            self._print_multi_agent_stats(df)
    
        if SAVE_CSV:
            filename = f'{RESULTS_DIR}/multi_agent_results_{noise_type}_level{noise_level}.csv'
            df.to_csv(filename, index=False, encoding='utf-8')
            if self.verbose:
                print(f"\nРезультаты сохранены в {filename}")
    
        return df, results
    
    
    
    
    def _process_self_reflection(self, example, idx, style_idx):
        """Обработка одного примера для саморефлексии"""
        context = example['context']
        question = example['question']
        true_answer = example['answers']['text'][0] if example['answers']['text'] else ''
        
        answers = []
        metrics = []
        
        # Раунд 1: initial
        prompt = initial_prompt(context, question)
        answer = self.agent.generate_response(prompt)
        answers.append(answer)
        
        # Раунды 2-N: self_reflection
        for round_num in range(1, SELF_REFLECTION_ROUNDS):
            prompt = self_reflection_prompt(context, question, answers[-1], style_idx)
            answer = self.agent.generate_response(prompt)
            answers.append(answer)
        
        # Метрики для каждого раунда
        for i, ans in enumerate(answers):
            em = exact_match(true_answer, ans)
            f1 = f1_score(true_answer, ans)
            sem = semantic_similarity(true_answer, ans, self.semantic_model)
            metrics.append({'em': em, 'f1': f1, 'sem': sem})
        
        return {
            'experiment_type': 'self_reflection',
            'style_idx': style_idx,
            'example_id': idx,
            'true_answer': true_answer,
            'answers': answers,
            'em_rounds': [m['em'] for m in metrics],
            'f1_rounds': [m['f1'] for m in metrics],
            'sem_rounds': [m['sem'] for m in metrics],
            'em_improvement': metrics[-1]['em'] - metrics[0]['em'],
            'f1_improvement': metrics[-1]['f1'] - metrics[0]['f1'],
            'sem_improvement': metrics[-1]['sem'] - metrics[0]['sem']
        }
    
    def _process_multi_agent(self, example, idx, level, noise_type, noise_func):
        """Обработка одного примера для мульти-агента"""
        context = example['context']
        question = example['question']
        true_answer = example['answers']['text'][0] if example['answers']['text'] else ''
        
        # Baseline
        prompt0 = initial_prompt(context, question)
        baseline_answer = self.agent.generate_response(prompt0)
        
        # Инициализация агентов
        initial_answers = [self.agent.generate_response(prompt0) for _ in range(N_AGENTS)]
        current_answers = initial_answers.copy()
        
        # Раунды коммуникации
        for round_num in range(1, N_ROUNDS):
            received = {i: {} for i in range(N_AGENTS)}
            
            for sender in range(N_AGENTS):
                msg = current_answers[sender]
                for receiver in range(N_AGENTS):
                    if sender == receiver:
                        continue
                    seed = SEED + idx*1000 + round_num*100 + sender*10 + receiver + int(level * 10000)
                    noisy_msg = noise_func(msg, seed=seed)
                    received[receiver][sender] = noisy_msg
            
            new_answers = []
            for agent_idx in range(N_AGENTS):
                others_msgs = [f"от Агента {other+1}: {received[agent_idx][other]}" 
                               for other in range(N_AGENTS) if other != agent_idx]
                prompt = refinement_prompt(context, question, current_answers[agent_idx], others_msgs)
                new_answer = self.agent.generate_response(prompt)
                new_answers.append(new_answer)
            current_answers = new_answers
        
        # Метрики
        em_base = exact_match(true_answer, baseline_answer)
        f1_base = f1_score(true_answer, baseline_answer)
        sem_base = semantic_similarity(true_answer, baseline_answer, self.semantic_model)
        
        agent_results = []
        for agent_idx, ans in enumerate(current_answers):
            em = exact_match(true_answer, ans)
            f1 = f1_score(true_answer, ans)
            sem = semantic_similarity(true_answer, ans, self.semantic_model)
            
            agent_results.append({
                'experiment_type': 'multi_agent',
                'noise_type': noise_type,
                'noise_level': level,
                'example_id': idx,
                'agent': agent_idx,
                'true_answer': true_answer,
                'baseline_answer': baseline_answer,
                'agent_answer': ans,
                'em_baseline': em_base,
                'f1_baseline': f1_base,
                'sem_baseline': sem_base,
                'em_agent': em,
                'f1_agent': f1,
                'sem_agent': sem,
                'improvement_em': em - em_base,
                'improvement_f1': f1 - f1_base,
                'improvement_sem': sem - sem_base
            })
        
        return agent_results
    
    # def _print_self_reflection_stats(self, df):
    #     """Статистика по саморефлексии"""
    #     print(f"\n{'='*80}")
    #     print(f"СТАТИСТИКА: САМОРЕФЛЕКСИЯ")
    #     print(f"{'='*80}")
        
    #     for style in SELF_REFLECTION_STYLES:
    #         style_data = df[df['style_idx'] == style]
    #         print(f"\nСтиль {style}:")
    #         print(f"  Раунд 1 EM: {np.mean([r[0] for r in style_data['em_rounds']]):.4f}")
    #         print(f"  Раунд {SELF_REFLECTION_ROUNDS} EM: {np.mean([r[-1] for r in style_data['em_rounds']]):.4f}")
    #         print(f"  Улучшение EM: {style_data['em_improvement'].mean():+.4f}")
    
    
    def _print_self_reflection_stats(self, df):
        """Статистика по саморефлексии"""
        print(f"\n{'='*80}")
        print(f"СТАТИСТИКА: САМОРЕФЛЕКСИЯ")
        print(f"{'='*80}")
    
        for style in df['style_idx'].unique():
            style_data = df[df['style_idx'] == style]
            print(f"\nСтиль {style}:")
            print(f"  Раунд 1 EM: {style_data['em_first'].mean():.4f}")
            print(f"  Раунд {SELF_REFLECTION_ROUNDS} EM: {style_data['em_last'].mean():.4f}")
            print(f"  Улучшение EM: {style_data['improvement_em'].mean():+.4f}")
            print(f"  Улучшилось примеров: {(style_data['improvement_em'] > 0).sum()} ({((style_data['improvement_em'] > 0).sum() / len(style_data) * 100):.1f}%)")
            print(f"  Ухудшилось примеров: {(style_data['improvement_em'] < 0).sum()} ({((style_data['improvement_em'] < 0).sum() / len(style_data) * 100):.1f}%)")
    
    # def _print_multi_agent_stats(self, df):
    #     """Статистика по мульти-агенту"""
    #     print(f"\n{'='*80}")
    #     print(f"СТАТИСТИКА: МУЛЬТИАГЕНТ")
    #     print(f"{'='*80}")
        
    #     print(f"\nBaseline EM: {df['em_baseline'].mean():.4f}")
    #     print(f"Агенты EM: {df['em_agent'].mean():.4f}")
    #     print(f"Улучшение: {df['improvement_em'].mean():+.4f}")
        
    #     for noise_type in NOISE_TYPES:
    #         type_data = df[df['noise_type'] == noise_type]
    #         print(f"\n{noise_type.upper()}:")
    #         for level in NOISE_LEVELS:
    #             level_data = type_data[type_data['noise_level'] == level]
    #             print(f"  Level {level}: Улучшение EM = {level_data['improvement_em'].mean():+.4f}")
    
    
    def _print_multi_agent_stats(self, df):
        """Статистика по мульти-агенту"""
        print(f"\n{'='*80}")
        print(f"СТАТИСТИКА: МУЛЬТИАГЕНТ")
        print(f"{'='*80}")
    
        # Общая статистика по всем условиям
        print(f"\n--- ОБЩАЯ СТАТИСТИКА ---")
        print(f"Baseline EM:   {df['em_baseline'].mean():.4f}")
        print(f"Агенты EM:     {df['em_agent'].mean():.4f}")
        print(f"Улучшение EM:  {df['improvement_em'].mean():+.4f}")
        print()
        print(f"Baseline F1:   {df['f1_baseline'].mean():.4f}")
        print(f"Агенты F1:     {df['f1_agent'].mean():.4f}")
        print(f"Улучшение F1:  {df['improvement_f1'].mean():+.4f}")
        print()
        print(f"Baseline SEM:  {df['sem_baseline'].mean():.4f}")
        print(f"Агенты SEM:    {df['sem_agent'].mean():.4f}")
        print(f"Улучшение SEM: {df['improvement_sem'].mean():+.4f}")
    
        # Статистика по типам шума и уровням
        print(f"\n--- СТАТИСТИКА ПО ТИПАМ ШУМА ---")
    
        for noise_type in NOISE_TYPES:
            type_data = df[df['noise_type'] == noise_type]
            print(f"\n{noise_type.upper()}:")
            print(f"  EM:   Baseline={type_data['em_baseline'].mean():.4f}, "
                f"Agents={type_data['em_agent'].mean():.4f}, "
                f"Improvement={type_data['improvement_em'].mean():+.4f}")
            print(f"  F1:   Baseline={type_data['f1_baseline'].mean():.4f}, "
                f"Agents={type_data['f1_agent'].mean():.4f}, "
                f"Improvement={type_data['improvement_f1'].mean():+.4f}")
            print(f"  SEM:  Baseline={type_data['sem_baseline'].mean():.4f}, "
                f"Agents={type_data['sem_agent'].mean():.4f}, "
                f"Improvement={type_data['improvement_sem'].mean():+.4f}")
        
            # Детальная статистика по уровням шума
            print(f"\n  По уровням шума:")
            for level in NOISE_LEVELS:
                level_data = type_data[type_data['noise_level'] == level]
                if len(level_data) > 0:
                    print(f"    Level {level}:")
                    print(f"      EM:   {level_data['improvement_em'].mean():+.4f} "
                      f"(base={level_data['em_baseline'].mean():.4f}, agent={level_data['em_agent'].mean():.4f})")
                    print(f"      F1:   {level_data['improvement_f1'].mean():+.4f} "
                      f"(base={level_data['f1_baseline'].mean():.4f}, agent={level_data['f1_agent'].mean():.4f})")
                    print(f"      SEM:  {level_data['improvement_sem'].mean():+.4f} "
                      f"(base={level_data['sem_baseline'].mean():.4f}, agent={level_data['sem_agent'].mean():.4f})")
    
        # Сводная таблица улучшений
        print(f"\n--- СВОДНАЯ ТАБЛИЦА УЛУЧШЕНИЙ (EM) ---")
        improvement_matrix = df.pivot_table(
            values='improvement_em',
            index='noise_type',
            columns='noise_level',
            aggfunc='mean'
        ).round(4)
        print(improvement_matrix)
    
        print(f"\n--- СВОДНАЯ ТАБЛИЦА УЛУЧШЕНИЙ (F1) ---")
        improvement_matrix_f1 = df.pivot_table(
            values='improvement_f1',
            index='noise_type',
            columns='noise_level',
            aggfunc='mean'
        ).round(4)
        print(improvement_matrix_f1)
    
        print(f"\n--- СВОДНАЯ ТАБЛИЦА УЛУЧШЕНИЙ (SEM) ---")
        improvement_matrix_sem = df.pivot_table(
            values='improvement_sem',
            index='noise_type',
            columns='noise_level',
            aggfunc='mean'
        ).round(4)
        print(improvement_matrix_sem)
    
    def _setup_seed(self, seed):
        import random, numpy as np, torch
        random.seed(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
    
    def _setup_device(self, device_id):
        import torch
        if torch.cuda.is_available():
            if device_id < torch.cuda.device_count():
                return f"cuda:{device_id}"
            return "cuda:0"
        return "cpu"