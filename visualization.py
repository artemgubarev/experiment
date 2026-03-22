import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from datetime import datetime

# Настройка стилей
plt.style.use('seaborn-v0_8-darkgrid')
sns.set_palette("husl")
plt.rcParams['figure.figsize'] = (12, 8)
plt.rcParams['font.size'] = 12
plt.rcParams['axes.labelsize'] = 14
plt.rcParams['axes.titlesize'] = 16
plt.rcParams['legend.fontsize'] = 11
plt.rcParams['figure.dpi'] = 100


class ExperimentVisualizer:
    """Класс для визуализации результатов экспериментов"""
    
    def __init__(self, results_dir='results'):
        """
        Инициализация визуализатора
        
        Args:
            results_dir: директория для сохранения графиков
        """
        self.results_dir = results_dir
        os.makedirs(results_dir, exist_ok=True)
        
        # Создаем поддиректории
        self.plots_dir = os.path.join(results_dir, 'plots')
        self.tables_dir = os.path.join(results_dir, 'tables')
        os.makedirs(self.plots_dir, exist_ok=True)
        os.makedirs(self.tables_dir, exist_ok=True)
        
        print(f"Результаты будут сохранены в: {self.results_dir}")
        print(f"Графики: {self.plots_dir}")
        print(f"Таблицы: {self.tables_dir}")
    
    def load_results(self, baseline_path=None, self_reflection_path=None, multi_agent_path=None):
        """
        Загрузка результатов из CSV файлов
        
        Args:
            baseline_path: путь к файлу с baseline результатами
            self_reflection_path: путь к файлу с self-reflection результатами
            multi_agent_path: путь к файлу с multi-agent результатами
        
        Returns:
            dict: словарь с DataFrame'ами
        """
        results = {}
        
        if baseline_path and os.path.exists(baseline_path):
            results['baseline'] = pd.read_csv(baseline_path)
            print(f"Загружен baseline: {len(results['baseline'])} записей")
        
        if self_reflection_path and os.path.exists(self_reflection_path):
            results['self_reflection'] = pd.read_csv(self_reflection_path)
            print(f"Загружен self-reflection: {len(results['self_reflection'])} записей")
        
        if multi_agent_path and os.path.exists(multi_agent_path):
            results['multi_agent'] = pd.read_csv(multi_agent_path)
            print(f"Загружен multi-agent: {len(results['multi_agent'])} записей")
        
        return results
    
    
    def plot_self_reflection_full_analysis(self, df):
        """
        Полный анализ self-reflection: распределения, сравнения, улучшения
        
        Args:
            df: DataFrame с результатами self-reflection
        """
        
        metrics = ['em', 'f1', 'sem']
        titles = ['Exact Match (EM)', 'F1-Score', 'Semantic Similarity']
        
        # ============================================================
        # 1. ГИСТОГРАММЫ: распределение метрик для первого и второго ответов
        # ============================================================
        fig, axes = plt.subplots(2, 3, figsize=(18, 10))
        
        for i, (metric, title) in enumerate(zip(metrics, titles)):
            # Первый ответ
            ax1 = axes[0, i]
            data_first = df[f'{metric}_first'].values
            ax1.hist(data_first, bins=20, alpha=0.7, color='blue', 
                    edgecolor='black', linewidth=1, density=True)
            ax1.axvline(np.mean(data_first), color='darkblue', linestyle='--', 
                       linewidth=2, label=f'Mean: {np.mean(data_first):.3f}')
            ax1.axvline(np.median(data_first), color='lightblue', linestyle=':', 
                       linewidth=2, label=f'Median: {np.median(data_first):.3f}')
            ax1.set_xlabel(title)
            ax1.set_ylabel('Density')
            ax1.set_title(f'First Answer: {title} Distribution')
            ax1.legend()
            ax1.grid(True, alpha=0.3)
            ax1.set_xlim(-0.05, 1.05)
            
            # Второй ответ
            ax2 = axes[1, i]
            data_second = df[f'{metric}_second'].values
            ax2.hist(data_second, bins=20, alpha=0.7, color='green', 
                    edgecolor='black', linewidth=1, density=True)
            ax2.axvline(np.mean(data_second), color='darkgreen', linestyle='--', 
                       linewidth=2, label=f'Mean: {np.mean(data_second):.3f}')
            ax2.axvline(np.median(data_second), color='lightgreen', linestyle=':', 
                       linewidth=2, label=f'Median: {np.median(data_second):.3f}')
            ax2.set_xlabel(title)
            ax2.set_ylabel('Density')
            ax2.set_title(f'Second Answer: {title} Distribution')
            ax2.legend()
            ax2.grid(True, alpha=0.3)
            ax2.set_xlim(-0.05, 1.05)
        
        plt.suptitle('Self-Reflection: Distributions of First and Second Answers', 
                    fontsize=16, fontweight='bold')
        plt.tight_layout()
        
        filename = os.path.join(self.plots_dir, '1_distributions.png')
        plt.savefig(filename, dpi=150, bbox_inches='tight')
        plt.show()
        print(f"Saved: {filename}")
        
        # ============================================================
        # 2. BOX PLOTS: сравнение первого и второго ответов
        # ============================================================
        fig, axes = plt.subplots(1, 3, figsize=(15, 6))
        
        for i, (metric, title) in enumerate(zip(metrics, titles)):
            ax = axes[i]
            
            data_first = df[f'{metric}_first'].values
            data_second = df[f'{metric}_second'].values
            
            # Создаем box plot
            bp = ax.boxplot([data_first, data_second], 
                           labels=['First Answer', 'Second Answer'],
                           patch_artist=True, showmeans=True, 
                           meanprops={'marker': 'o', 'markerfacecolor': 'red', 'markersize': 8})
            
            # Цвета
            bp['boxes'][0].set_facecolor('lightblue')
            bp['boxes'][1].set_facecolor('lightgreen')
            
            # Добавляем точки для каждого примера
            x_positions = [1] * len(data_first) + [2] * len(data_second)
            y_values = list(data_first) + list(data_second)
            
            # Добавляем jitter для лучшей видимости
            jitter = np.random.normal(0, 0.04, len(y_values))
            ax.scatter(np.array(x_positions) + jitter, y_values, 
                      alpha=0.3, s=20, color='gray')
            
            ax.set_ylabel(title)
            ax.set_title(f'Comparison: {title}')
            ax.grid(True, alpha=0.3, axis='y')
            ax.set_ylim(-0.05, 1.05)
            
            # Добавляем статистику
            ax.text(0.5, 0.95, f'Mean1: {np.mean(data_first):.3f}\nMean2: {np.mean(data_second):.3f}',
                   transform=ax.transAxes, fontsize=10, verticalalignment='top',
                   bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))
        
        plt.suptitle('Self-Reflection: First vs Second Answer (Box Plot)', 
                    fontsize=16, fontweight='bold')
        plt.tight_layout()
        
        filename = os.path.join(self.plots_dir, '2_boxplot_comparison.png')
        plt.savefig(filename, dpi=150, bbox_inches='tight')
        plt.show()
        print(f"Saved: {filename}")
        
        # ============================================================
        # 3. ГИСТОГРАММА УЛУЧШЕНИЙ
        # ============================================================
        fig, axes = plt.subplots(1, 3, figsize=(15, 5))
        
        for i, (metric, title) in enumerate(zip(metrics, titles)):
            ax = axes[i]
            
            improvements = df[f'improvement_{metric}'].values
            
            # Гистограмма улучшений
            n, bins, patches = ax.hist(improvements, bins=20, alpha=0.7, 
                                       color='purple', edgecolor='black', linewidth=1)
            
            # Цвета для положительных и отрицательных улучшений
            for j, (patch, bin_edge) in enumerate(zip(patches, bins[:-1])):
                if bin_edge < 0:
                    patch.set_facecolor('red')
                    patch.set_alpha(0.6)
                else:
                    patch.set_facecolor('green')
                    patch.set_alpha(0.6)
            
            ax.axvline(0, color='black', linestyle='-', linewidth=1, alpha=0.5, label='No change')
            ax.axvline(np.mean(improvements), color='blue', linestyle='--', 
                      linewidth=2, label=f'Mean: {np.mean(improvements):+.4f}')
            ax.axvline(np.median(improvements), color='cyan', linestyle=':', 
                      linewidth=2, label=f'Median: {np.median(improvements):+.4f}')
            
            ax.set_xlabel(f'Improvement in {title}')
            ax.set_ylabel('Frequency')
            ax.set_title(f'Improvement Distribution: {title}')
            ax.legend()
            ax.grid(True, alpha=0.3)
            
            # Добавляем статистику
            improved = (improvements > 0).sum()
            worsened = (improvements < 0).sum()
            unchanged = (improvements == 0).sum()
            total = len(improvements)
            
            stats_text = f'Improved: {improved} ({improved/total*100:.1f}%)\nWorsened: {worsened} ({worsened/total*100:.1f}%)\nUnchanged: {unchanged} ({unchanged/total*100:.1f}%)'
            ax.text(0.95, 0.95, stats_text, transform=ax.transAxes, fontsize=9,
                   verticalalignment='top', horizontalalignment='right',
                   bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))
        
        plt.suptitle('Self-Reflection: Improvement Distribution', 
                    fontsize=16, fontweight='bold')
        plt.tight_layout()
        
        filename = os.path.join(self.plots_dir, '3_improvement_distribution.png')
        plt.savefig(filename, dpi=150, bbox_inches='tight')
        plt.show()
        print(f"Saved: {filename}")
        
        # ============================================================
        # 4. LINE PLOT: изменение метрик для каждого примера
        # ============================================================
        # fig, axes = plt.subplots(1, 3, figsize=(18, 6))
        
        # for i, (metric, title) in enumerate(zip(metrics, titles)):
        #     ax = axes[i]
            
        #     # Берем первые 30 примеров для наглядности (или все)
        #     n_examples = min(30, len(df))
            
        #     x = range(n_examples)
        #     y_first = df[f'{metric}_first'].values[:n_examples]
        #     y_second = df[f'{metric}_second'].values[:n_examples]
            
        #     # Линии
        #     ax.plot(x, y_first, 'o-', label='First Answer', alpha=0.7, markersize=4, linewidth=1)
        #     ax.plot(x, y_second, 's-', label='Second Answer', alpha=0.7, markersize=4, linewidth=1)
            
        #     # Заполняем область между линиями
        #     ax.fill_between(x, y_first, y_second, alpha=0.3, 
        #                    where=(y_second > y_first), color='green', label='Improvement')
        #     ax.fill_between(x, y_first, y_second, alpha=0.3,
        #                    where=(y_second < y_first), color='red', label='Degradation')
            
        #     ax.set_xlabel('Example Index')
        #     ax.set_ylabel(title)
        #     ax.set_title(f'{title} per Example')
        #     ax.legend()
        #     ax.grid(True, alpha=0.3)
        #     ax.set_ylim(-0.05, 1.05)
        
        # plt.suptitle('Self-Reflection: Per-Example Comparison', 
        #             fontsize=16, fontweight='bold')
        # plt.tight_layout()
        
        # filename = os.path.join(self.plots_dir, '4_per_example_comparison.png')
        # plt.savefig(filename, dpi=150, bbox_inches='tight')
        # plt.show()
        # print(f"Saved: {filename}")
        
        # # ============================================================
        # # 5. ECDF (Empirical Cumulative Distribution Function)
        # # ============================================================
        # fig, axes = plt.subplots(1, 3, figsize=(15, 5))
        
        # for i, (metric, title) in enumerate(zip(metrics, titles)):
        #     ax = axes[i]
            
        #     data_first = df[f'{metric}_first'].values
        #     data_second = df[f'{metric}_second'].values
            
        #     # Сортируем данные
        #     first_sorted = np.sort(data_first)
        #     second_sorted = np.sort(data_second)
            
        #     # Вычисляем ECDF
        #     y_first = np.arange(1, len(first_sorted) + 1) / len(first_sorted)
        #     y_second = np.arange(1, len(second_sorted) + 1) / len(second_sorted)
            
        #     ax.step(first_sorted, y_first, where='post', label='First Answer', linewidth=2)
        #     ax.step(second_sorted, y_second, where='post', label='Second Answer', linewidth=2)
            
        #     ax.set_xlabel(title)
        #     ax.set_ylabel('Cumulative Probability')
        #     ax.set_title(f'ECDF: {title}')
        #     ax.legend()
        #     ax.grid(True, alpha=0.3)
        #     ax.set_xlim(-0.05, 1.05)
        
        # plt.suptitle('Self-Reflection: Empirical Cumulative Distribution Functions', 
        #             fontsize=16, fontweight='bold')
        # plt.tight_layout()
        
        # filename = os.path.join(self.plots_dir, '5_ecdf.png')
        # plt.savefig(filename, dpi=150, bbox_inches='tight')
        # plt.show()
        # print(f"Saved: {filename}")
        
        # # ============================================================
        # # 6. HEATMAP: матрица корреляции метрик
        # # ============================================================
        # fig, ax = plt.subplots(figsize=(10, 8))
        
        # # Выбираем все метрики для корреляции
        # corr_metrics = [f'{m}_first' for m in metrics] + \
        #                [f'{m}_second' for m in metrics] + \
        #                [f'improvement_{m}' for m in metrics]
        
        # corr_matrix = df[corr_metrics].corr()
        
        # sns.heatmap(corr_matrix, annot=True, fmt='.2f', cmap='coolwarm', 
        #            center=0, ax=ax, square=True, 
        #            cbar_kws={'label': 'Correlation'})
        # ax.set_title('Correlation Matrix of Metrics', fontsize=14, fontweight='bold')
        
        # plt.tight_layout()
        
        # filename = os.path.join(self.plots_dir, '6_correlation_heatmap.png')
        # plt.savefig(filename, dpi=150, bbox_inches='tight')
        # plt.show()
        # print(f"Saved: {filename}")
        
        # # ============================================================
        # # 7. VIOLIN PLOT: распределение с плотностью
        # # ============================================================
        # fig, axes = plt.subplots(1, 3, figsize=(15, 6))
        
        # for i, (metric, title) in enumerate(zip(metrics, titles)):
        #     ax = axes[i]
            
        #     # Подготовка данных для violin plot
        #     data_to_plot = []
        #     labels = []
            
        #     data_to_plot.append(df[f'{metric}_first'].values)
        #     labels.append('First Answer')
        #     data_to_plot.append(df[f'{metric}_second'].values)
        #     labels.append('Second Answer')
            
        #     parts = ax.violinplot(data_to_plot, positions=[1, 2], 
        #                          showmeans=True, showmedians=True)
            
        #     # Цвета
        #     parts['bodies'][0].set_facecolor('lightblue')
        #     parts['bodies'][0].set_alpha(0.7)
        #     parts['bodies'][1].set_facecolor('lightgreen')
        #     parts['bodies'][1].set_alpha(0.7)
            
        #     ax.set_xticks([1, 2])
        #     ax.set_xticklabels(labels)
        #     ax.set_ylabel(title)
        #     ax.set_title(f'Violin Plot: {title}')
        #     ax.grid(True, alpha=0.3, axis='y')
        #     ax.set_ylim(-0.05, 1.05)
        
        # plt.suptitle('Self-Reflection: Violin Plots (Distribution Density)', 
        #             fontsize=16, fontweight='bold')
        # plt.tight_layout()
        
        # filename = os.path.join(self.plots_dir, '7_violin_plots.png')
        # plt.savefig(filename, dpi=150, bbox_inches='tight')
        # plt.show()
        # print(f"Saved: {filename}")
        
        # Сохраняем статистику в CSV
        stats = {}
        for metric in metrics:
            stats[f'{metric}_first'] = {
                'mean': df[f'{metric}_first'].mean(),
                'std': df[f'{metric}_first'].std(),
                'median': df[f'{metric}_first'].median(),
                'min': df[f'{metric}_first'].min(),
                'max': df[f'{metric}_first'].max(),
                'q1': df[f'{metric}_first'].quantile(0.25),
                'q3': df[f'{metric}_first'].quantile(0.75)
            }
            stats[f'{metric}_second'] = {
                'mean': df[f'{metric}_second'].mean(),
                'std': df[f'{metric}_second'].std(),
                'median': df[f'{metric}_second'].median(),
                'min': df[f'{metric}_second'].min(),
                'max': df[f'{metric}_second'].max(),
                'q1': df[f'{metric}_second'].quantile(0.25),
                'q3': df[f'{metric}_second'].quantile(0.75)
            }
            stats[f'improvement_{metric}'] = {
                'mean': df[f'improvement_{metric}'].mean(),
                'std': df[f'improvement_{metric}'].std(),
                'median': df[f'improvement_{metric}'].median(),
                'min': df[f'improvement_{metric}'].min(),
                'max': df[f'improvement_{metric}'].max(),
                'improved_pct': (df[f'improvement_{metric}'] > 0).sum() / len(df) * 100,
                'worsened_pct': (df[f'improvement_{metric}'] < 0).sum() / len(df) * 100
            }
        
        stats_df = pd.DataFrame(stats).T
        stats_df.to_csv(os.path.join(self.tables_dir, 'self_reflection_full_stats.csv'))
        
        return stats_df
    
    def plot_baseline_results(self, df):
        """
        Визуализация baseline результатов
        """
        fig, axes = plt.subplots(1, 3, figsize=(15, 5))
        
        metrics = ['em', 'f1', 'sem']
        titles = ['Exact Match (EM)', 'F1-Score', 'Semantic Similarity']
        
        for i, (metric, title) in enumerate(zip(metrics, titles)):
            ax = axes[i]
            
            # Гистограмма
            ax.hist(df[metric], bins=20, alpha=0.7, edgecolor='black', linewidth=1)
            ax.axvline(df[metric].mean(), color='red', linestyle='--', 
                      linewidth=2, label=f'Mean: {df[metric].mean():.3f}')
            
            ax.set_xlabel(title)
            ax.set_ylabel('Frequency')
            ax.set_title(f'Distribution of {title}')
            ax.legend()
            ax.grid(True, alpha=0.3)
        
        plt.suptitle('Baseline Experiment Results', fontsize=16, fontweight='bold')
        plt.tight_layout()
        
        # Сохраняем
        filename = os.path.join(self.plots_dir, 'baseline_distribution.png')
        plt.savefig(filename, dpi=150, bbox_inches='tight')
        plt.show()
        print(f"Сохранено: {filename}")
        
        # Статистика
        stats = df[metrics].agg(['mean', 'std', 'min', 'max']).round(4)
        stats.to_csv(os.path.join(self.tables_dir, 'baseline_stats.csv'))
        
        return stats
    
    def plot_self_reflection_results(self, df):
        """
        Визуализация self-reflection результатов
        """
        # 1. Сравнение первого и второго ответов
        fig, axes = plt.subplots(2, 3, figsize=(15, 10))
        
        metrics = ['em', 'f1', 'sem']
        titles = ['Exact Match (EM)', 'F1-Score', 'Semantic Similarity']
        
        # Первый ряд: распределения
        for i, (metric, title) in enumerate(zip(metrics, titles)):
            ax = axes[0, i]
            
            ax.hist(df[f'{metric}_first'], bins=20, alpha=0.5, label='First Answer', 
                   edgecolor='black', linewidth=1)
            ax.hist(df[f'{metric}_second'], bins=20, alpha=0.5, label='Second Answer',
                   edgecolor='black', linewidth=1)
            
            ax.set_xlabel(title)
            ax.set_ylabel('Frequency')
            ax.set_title(f'Distribution of {title}')
            ax.legend()
            ax.grid(True, alpha=0.3)
        
        # Второй ряд: улучшения
        for i, (metric, title) in enumerate(zip(metrics, titles)):
            ax = axes[1, i]
            
            improvements = df[f'improvement_{metric}']
            
            ax.hist(improvements, bins=20, alpha=0.7, color='green', 
                   edgecolor='black', linewidth=1)
            ax.axvline(improvements.mean(), color='red', linestyle='--', 
                      linewidth=2, label=f'Mean: {improvements.mean():+.4f}')
            ax.axvline(0, color='black', linestyle='-', linewidth=1, alpha=0.5)
            
            ax.set_xlabel(f'Improvement in {title}')
            ax.set_ylabel('Frequency')
            ax.set_title(f'Improvement Distribution')
            ax.legend()
            ax.grid(True, alpha=0.3)
        
        plt.suptitle('Self-Reflection Experiment Results', fontsize=16, fontweight='bold')
        plt.tight_layout()
        
        filename = os.path.join(self.plots_dir, 'self_reflection_results.png')
        plt.savefig(filename, dpi=150, bbox_inches='tight')
        plt.show()
        print(f"Сохранено: {filename}")
        
        # 2. Box plot сравнения
        fig, axes = plt.subplots(1, 3, figsize=(15, 5))
        
        for i, (metric, title) in enumerate(zip(metrics, titles)):
            ax = axes[i]
            
            data_to_plot = [df[f'{metric}_first'], df[f'{metric}_second']]
            bp = ax.boxplot(data_to_plot, labels=['First Answer', 'Second Answer'], 
                           patch_artist=True)
            
            bp['boxes'][0].set_facecolor('lightblue')
            bp['boxes'][1].set_facecolor('lightgreen')
            
            ax.set_ylabel(title)
            ax.set_title(f'Comparison: {title}')
            ax.grid(True, alpha=0.3)
        
        plt.suptitle('Self-Reflection: First vs Second Answer', fontsize=16, fontweight='bold')
        plt.tight_layout()
        
        filename = os.path.join(self.plots_dir, 'self_reflection_comparison.png')
        plt.savefig(filename, dpi=150, bbox_inches='tight')
        plt.show()
        print(f"Сохранено: {filename}")
        
        # Статистика
        first_stats = df[[f'{m}_first' for m in metrics]].agg(['mean', 'std']).round(4)
        second_stats = df[[f'{m}_second' for m in metrics]].agg(['mean', 'std']).round(4)
        improvement_stats = df[[f'improvement_{m}' for m in metrics]].agg(['mean', 'std', 'min', 'max']).round(4)
        
        first_stats.to_csv(os.path.join(self.tables_dir, 'self_reflection_first_stats.csv'))
        second_stats.to_csv(os.path.join(self.tables_dir, 'self_reflection_second_stats.csv'))
        improvement_stats.to_csv(os.path.join(self.tables_dir, 'self_reflection_improvement_stats.csv'))
        
        return first_stats, second_stats, improvement_stats
    
    def plot_multi_agent_results(self, df):
        """
        Визуализация multi-agent результатов
        """
        # Группируем по типу шума и уровню
        summary = df.groupby(['noise_type', 'noise_level']).agg({
            'em_baseline': 'mean',
            'em_agent': 'mean',
            'f1_baseline': 'mean',
            'f1_agent': 'mean',
            'sem_baseline': 'mean',
            'sem_agent': 'mean'
        }).reset_index()
        
        # Вычисляем улучшения
        summary['em_improvement'] = summary['em_agent'] - summary['em_baseline']
        summary['f1_improvement'] = summary['f1_agent'] - summary['f1_baseline']
        summary['sem_improvement'] = summary['sem_agent'] - summary['sem_baseline']
        
        # 1. Сравнение baseline vs agents по типам шума
        fig, axes = plt.subplots(2, 3, figsize=(18, 10))
        
        noise_types = df['noise_type'].unique()
        metrics = ['em', 'f1', 'sem']
        titles = ['Exact Match (EM)', 'F1-Score', 'Semantic Similarity']
        
        # Первый ряд: Baseline vs Agents по уровням шума
        for i, (metric, title) in enumerate(zip(metrics, titles)):
            ax = axes[0, i]
            
            for noise_type in noise_types:
                type_data = summary[summary['noise_type'] == noise_type]
                x = type_data['noise_level'].values
                y_baseline = type_data[f'{metric}_baseline'].values
                y_agent = type_data[f'{metric}_agent'].values
                
                ax.plot(x, y_baseline, 'o-', label=f'{noise_type} (baseline)', linewidth=2, markersize=8)
                ax.plot(x, y_agent, 's--', label=f'{noise_type} (agents)', linewidth=2, markersize=8)
            
            ax.set_xlabel('Noise Level')
            ax.set_ylabel(title)
            ax.set_title(f'{title}: Baseline vs Agents')
            ax.legend()
            ax.grid(True, alpha=0.3)
        
        # Второй ряд: Улучшения
        for i, (metric, title) in enumerate(zip(metrics, titles)):
            ax = axes[1, i]
            
            for noise_type in noise_types:
                type_data = summary[summary['noise_type'] == noise_type]
                x = type_data['noise_level'].values
                y = type_data[f'{metric}_improvement'].values
                
                ax.plot(x, y, 'o-', label=noise_type, linewidth=2, markersize=8)
                ax.fill_between(x, 0, y, alpha=0.3)
            
            ax.axhline(0, color='black', linestyle='-', linewidth=1, alpha=0.5)
            ax.set_xlabel('Noise Level')
            ax.set_ylabel(f'Improvement in {title}')
            ax.set_title(f'Improvement from Communication')
            ax.legend()
            ax.grid(True, alpha=0.3)
        
        plt.suptitle('Multi-Agent Experiment Results', fontsize=16, fontweight='bold')
        plt.tight_layout()
        
        filename = os.path.join(self.plots_dir, 'multi_agent_results.png')
        plt.savefig(filename, dpi=150, bbox_inches='tight')
        plt.show()
        print(f"Сохранено: {filename}")
        
        # 2. Тепловая карта улучшений
        fig, axes = plt.subplots(1, 3, figsize=(15, 5))
        
        for i, (metric, title) in enumerate(zip(metrics, titles)):
            ax = axes[i]
            
            # Создаем матрицу для тепловой карты
            pivot_table = summary.pivot(index='noise_type', columns='noise_level', 
                                       values=f'{metric}_improvement')
            
            sns.heatmap(pivot_table, annot=True, fmt='.3f', cmap='RdYlGn', 
                       center=0, ax=ax, cbar_kws={'label': 'Improvement'})
            ax.set_title(f'Improvement Heatmap: {title}')
        
        plt.suptitle('Improvement Heatmaps by Noise Type and Level', fontsize=16, fontweight='bold')
        plt.tight_layout()
        
        filename = os.path.join(self.plots_dir, 'multi_agent_heatmap.png')
        plt.savefig(filename, dpi=150, bbox_inches='tight')
        plt.show()
        print(f"Сохранено: {filename}")
        
        # Сохраняем статистику
        summary.to_csv(os.path.join(self.tables_dir, 'multi_agent_summary.csv'), index=False)
        
        return summary
    
    def plot_comparison_all_experiments(self, baseline_df, self_reflection_df, multi_agent_df):
        """
        Сравнение всех трех экспериментов
        """
        fig, axes = plt.subplots(1, 3, figsize=(15, 5))
        
        metrics = ['em', 'f1', 'sem']
        titles = ['Exact Match (EM)', 'F1-Score', 'Semantic Similarity']
        
        for i, (metric, title) in enumerate(zip(metrics, titles)):
            ax = axes[i]
            
            # Собираем данные
            baseline_mean = baseline_df[metric].mean()
            sr_mean = self_reflection_df[f'{metric}_second'].mean()
            
            # Для multi-agent берем среднее по всем условиям
            if 'em_agent' in multi_agent_df.columns:
                ma_mean = multi_agent_df[f'{metric}_agent'].mean()
            else:
                ma_mean = multi_agent_df[metric].mean()
            
            # Создаем bar plot
            x = ['Baseline', 'Self-Reflection', 'Multi-Agent']
            y = [baseline_mean, sr_mean, ma_mean]
            colors = ['lightblue', 'lightgreen', 'lightcoral']
            
            bars = ax.bar(x, y, color=colors, alpha=0.7, edgecolor='black', linewidth=1)
            
            # Добавляем значения на столбцы
            for bar, val in zip(bars, y):
                ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.01,
                       f'{val:.3f}', ha='center', va='bottom', fontweight='bold')
            
            ax.set_ylabel(title)
            ax.set_title(f'Comparison: {title}')
            ax.set_ylim(0, max(y) + 0.1)
            ax.grid(True, alpha=0.3, axis='y')
        
        plt.suptitle('Comparison of All Experiments', fontsize=16, fontweight='bold')
        plt.tight_layout()
        
        filename = os.path.join(self.plots_dir, 'all_experiments_comparison.png')
        plt.savefig(filename, dpi=150, bbox_inches='tight')
        plt.show()
        print(f"Сохранено: {filename}")
    
    def plot_noise_type_comparison(self, multi_agent_df):
        """
        Сравнение разных типов шума
        """
        fig, axes = plt.subplots(1, 3, figsize=(18, 5))
        
        noise_types = multi_agent_df['noise_type'].unique()
        metrics = ['em', 'f1', 'sem']
        titles = ['Exact Match (EM)', 'F1-Score', 'Semantic Similarity']
        
        for i, (metric, title) in enumerate(zip(metrics, titles)):
            ax = axes[i]
            
            for noise_type in noise_types:
                type_data = multi_agent_df[multi_agent_df['noise_type'] == noise_type]
                summary = type_data.groupby('noise_level').agg({
                    f'{metric}_baseline': 'mean',
                    f'{metric}_agent': 'mean'
                }).reset_index()
                
                x = summary['noise_level']
                y_baseline = summary[f'{metric}_baseline']
                y_agent = summary[f'{metric}_agent']
                
                ax.plot(x, y_baseline, 'o-', label=f'{noise_type} (baseline)', linewidth=2, markersize=8)
                ax.plot(x, y_agent, 's--', label=f'{noise_type} (agents)', linewidth=2, markersize=8)
            
            ax.set_xlabel('Noise Level')
            ax.set_ylabel(title)
            ax.set_title(f'{title} by Noise Type')
            ax.legend()
            ax.grid(True, alpha=0.3)
        
        plt.suptitle('Performance by Noise Type', fontsize=16, fontweight='bold')
        plt.tight_layout()
        
        filename = os.path.join(self.plots_dir, 'noise_type_comparison.png')
        plt.savefig(filename, dpi=150, bbox_inches='tight')
        plt.show()
        print(f"Сохранено: {filename}")
    
    def generate_report(self, results):
        """
        Генерация полного отчета со всеми графиками
        """
        timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
        report_file = os.path.join(self.results_dir, f'experiment_report_{timestamp}.txt')
        
        with open(report_file, 'w', encoding='utf-8') as f:
            f.write("="*80 + "\n")
            f.write("ЭКСПЕРИМЕНТАЛЬНЫЙ ОТЧЕТ\n")
            f.write(f"Дата: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
            f.write("="*80 + "\n\n")
            
            if 'baseline' in results:
                f.write("1. BASELINE РЕЗУЛЬТАТЫ\n")
                f.write("-"*40 + "\n")
                baseline_stats = results['baseline'].agg(['mean', 'std']).round(4)
                f.write(baseline_stats.to_string())
                f.write("\n\n")
                
                self.plot_baseline_results(results['baseline'])
            
            if 'self_reflection' in results:
                f.write("2. SELF-REFLECTION РЕЗУЛЬТАТЫ\n")
                f.write("-"*40 + "\n")
                
                metrics = ['em', 'f1', 'sem']
                improvements = [f"improvement_{m}" for m in metrics]
                
                for metric, imp in zip(metrics, improvements):
                    f.write(f"{metric.upper()}:\n")
                    f.write(f"  First answer mean: {results['self_reflection'][f'{metric}_first'].mean():.4f}\n")
                    f.write(f"  Second answer mean: {results['self_reflection'][f'{metric}_second'].mean():.4f}\n")
                    f.write(f"  Improvement mean: {results['self_reflection'][imp].mean():+.4f}\n\n")
                
                self.plot_self_reflection_results(results['self_reflection'])
            
            if 'multi_agent' in results:
                f.write("3. MULTI-AGENT РЕЗУЛЬТАТЫ\n")
                f.write("-"*40 + "\n")
                
                summary = results['multi_agent'].groupby(['noise_type', 'noise_level']).agg({
                    'em_baseline': 'mean',
                    'em_agent': 'mean'
                }).reset_index()
                
                f.write("Улучшения по типам шума и уровням:\n")
                for noise_type in summary['noise_type'].unique():
                    f.write(f"\n{noise_type.upper()}:\n")
                    type_data = summary[summary['noise_type'] == noise_type]
                    for _, row in type_data.iterrows():
                        improvement = row['em_agent'] - row['em_baseline']
                        f.write(f"  Level {row['noise_level']}: {improvement:+.4f}\n")
                
                self.plot_multi_agent_results(results['multi_agent'])
                self.plot_noise_type_comparison(results['multi_agent'])
            
            # Сравнение всех экспериментов
            if len(results) >= 2:
                self.plot_comparison_all_experiments(
                    results.get('baseline'),
                    results.get('self_reflection'),
                    results.get('multi_agent')
                )
        
        print(f"\nОтчет сохранен: {report_file}")
        return report_file


def main():
    """
    Пример использования
    """
    # Создаем визуализатор
    visualizer = ExperimentVisualizer(results_dir='results')
    
    # Загружаем результаты
    results = visualizer.load_results(
        baseline_path='baseline_results.csv',
        self_reflection_path='self_reflection_results.csv',
        multi_agent_path='multi_agent_results.csv'
    )
    
    # Генерируем отчет
    if results:
        visualizer.generate_report(results)
    else:
        print("Не найдены файлы с результатами. Проверьте пути.")


if __name__ == "__main__":
    main()