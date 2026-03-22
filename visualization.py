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
    
    def plot_self_reflection_full_analysis(self, df):
        """
        Полный анализ self-reflection: распределения, сравнения, улучшения
        
        Args:
            df: DataFrame с результатами self-reflection
        """
        
        metrics = ['em', 'f1', 'sem']
        titles = ['Exact Match (EM)', 'F1-Score', 'Semantic Similarity']
        
        # ============================================================
        # ГИСТОГРАММА УЛУЧШЕНИЙ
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
        
        filename = os.path.join(self.plots_dir, 'improvement_distribution.png')
        plt.savefig(filename, dpi=150, bbox_inches='tight')
        plt.show()
        print(f"Saved: {filename}")
        
        # Сохраняем статистику в CSV
        stats = {}
        for metric in metrics:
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
        stats_df.to_csv(os.path.join(self.tables_dir, 'self_reflection_improvement_stats.csv'))
        
        return stats_df


def main():
    """
    Пример использования
    """
    # Создаем визуализатор
    visualizer = ExperimentVisualizer(results_dir='results')
    
    # Загружаем результаты self-reflection
    self_reflection_path = 'results/self_reflection_results.csv'
    
    if os.path.exists(self_reflection_path):
        df = pd.read_csv(self_reflection_path)
        print(f"Загружены результаты self-reflection: {len(df)} записей")
        
        # Генерируем гистограмму улучшений
        stats = visualizer.plot_self_reflection_full_analysis(df)
        print("\nСтатистика улучшений:")
        print(stats)
    else:
        print(f"Файл {self_reflection_path} не найден.")


if __name__ == "__main__":
    main()