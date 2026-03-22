import sys
from experiment_runner import ExperimentRunner


def print_menu():
    """Выводит меню выбора эксперимента"""
    print("\n" + "="*80)
    print("ВЫБОР ЭКСПЕРИМЕНТА")
    print("="*80)
    print("1. Саморефлексия (один агент, два промпта) - проверка эффекта второго промпта")
    print("2. Мультиагентный эксперимент (несколько агентов с коммуникацией)")
    print("3. Запустить оба эксперимента последовательно")
    print("0. Выход")
    print("="*80)


def main():
    runner = ExperimentRunner(verbose=True)
    runner.initialize()
    
    while True:
        print_menu()
        choice = input("\nВыберите эксперимент (0-3): ").strip()
        
        if choice == '1':
            runner.run_self_reflection_experiment()
        
        elif choice == '2':
            runner.run_multi_agent_experiment()
        
        elif choice == '0':
            print("\nЗавершение работы. До свидания!")
            break
        
        else:
            print("\nНеверный выбор. Пожалуйста, выберите 0-2.")


if __name__ == "__main__":
    if len(sys.argv) > 1:
        runner = ExperimentRunner(verbose=True)
        runner.initialize()
        
        if sys.argv[1] == 'self_reflection':
            runner.run_self_reflection_experiment()
        elif sys.argv[1] == 'multi_agent':
            runner.run_multi_agent_experiment()
        else:
            print(f"Неизвестный аргумент: {sys.argv[1]}")
            print("Доступные: self_reflection, multi_agent, both")
    else:
        main()