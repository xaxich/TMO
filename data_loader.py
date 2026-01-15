
import pandas as pd
import numpy as np
import joblib
import os
from config import DATA_DIR, TRAIN_FILE, TEST_FILE, SCALER_FILE


def load_data():
    """
    Загрузка предобработанных данных и scaler'а
    """
    print("=" * 60)
    print("ЗАГРУЗКА ДАННЫХ")
    print("=" * 60)

    # Загрузка данных
    train_path = os.path.join(DATA_DIR, TRAIN_FILE)
    test_path = os.path.join(DATA_DIR, TEST_FILE)

    train_df = pd.read_csv(train_path)
    test_df = pd.read_csv(test_path)

    print(f"Обучающая выборка: {train_df.shape}")
    print(f"Тестовая выборка: {test_df.shape}")

    # Загрузка scaler'а
    scaler_path = os.path.join(DATA_DIR, SCALER_FILE)
    scaler = joblib.load(scaler_path)
    print(f"Scaler загружен из: {scaler_path}")

    # Разделение на признаки и целевую переменную
    X_train = train_df.drop('target', axis=1)
    y_train = train_df['target']
    X_test = test_df.drop('target', axis=1)
    y_test = test_df['target']

    print(f"\nПризнаков: {X_train.shape[1]}")
    print(f"Классы обучающей выборки: {dict(y_train.value_counts())}")
    print(f"Классы тестовой выборки: {dict(y_test.value_counts())}")

    return X_train, X_test, y_train, y_test, scaler


def get_feature_names(X_train):
    """
    Получение имен признаков
    """
    if hasattr(X_train, 'columns'):
        return X_train.columns.tolist()
    else:
        return [f'feature_{i}' for i in range(X_train.shape[1])]