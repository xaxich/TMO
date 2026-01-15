
import os
import sys
import pandas as pd
import numpy as np


def setup_project():
    """
    Настройка проекта
    """
    print("=" * 60)
    print("НАСТРОЙКА ПРОЕКТА ML ДЛЯ БИНАРНОЙ КЛАССИФИКАЦИИ")
    print("=" * 60)

    # Проверка необходимых директорий
    required_dirs = ['data', 'models', 'results']

    for dir_name in required_dirs:
        if not os.path.exists(dir_name):
            os.makedirs(dir_name)
            print(f"✓ Создана директория: {dir_name}")
        else:
            print(f"✓ Директория существует: {dir_name}")

    # Проверка необходимых файлов
    required_files = {
        'data/train.csv': 'Обучающая выборка',
        'data/test.csv': 'Тестовая выборка',
        'data/standard_scaler.pkl': 'Сохраненный scaler'
    }

    for file_path, description in required_files.items():
        if os.path.exists(file_path):
            print(f"✓ Найден: {description} ({file_path})")
        else:
            print(f"✗ Отсутствует: {description} ({file_path})")
            return False

    print("\n" + "=" * 60)
    print("ПРОЕКТ УСПЕШНО НАСТРОЕН")
    print("=" * 60)

    return True


def print_section(title):
    """
    Печать заголовка секции
    """
    print("\n" + "=" * 60)
    print(f" {title}")
    print("=" * 60)


def save_results(df, filename, directory='results'):
    """
    Сохранение результатов
    """
    os.makedirs(directory, exist_ok=True)
    filepath = os.path.join(directory, filename)
    df.to_csv(filepath, index=False)
    print(f"Результаты сохранены: {filepath}")
    return filepath