
import os

# Базовые пути
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(BASE_DIR, 'data')
MODELS_DIR = os.path.join(BASE_DIR, 'models')
RESULTS_DIR = os.path.join(BASE_DIR, 'results')

# Файлы данных
TRAIN_FILE = 'train.csv'
TEST_FILE = 'test.csv'
SCALER_FILE = 'standard_scaler.pkl'

# Параметры
RANDOM_STATE = 42
TEST_SIZE = 0.2

# Параметры моделей
MODEL_PARAMS = {
    'RandomForest': {
        'n_estimators': [100, 200],
        'max_depth': [10, 20, None],
        'min_samples_split': [2, 5]
    },
    'XGBoost': {
        'n_estimators': [100, 200],
        'max_depth': [3, 5, 7],
        'learning_rate': [0.01, 0.1]
    },
    'LogisticRegression': {
        'C': [0.1, 1.0, 10.0],
        'penalty': ['l2']
    }
}

# Создание директорий
for dir_path in [DATA_DIR, MODELS_DIR, RESULTS_DIR]:
    os.makedirs(dir_path, exist_ok=True)

print("="*60)
print("КОНФИГУРАЦИЯ ПРОЕКТА")
print("="*60)
print(f"Базовая папка: {BASE_DIR}")
print(f"Папка с данными: {DATA_DIR}")
print(f"Папка с моделями: {MODELS_DIR}")
print(f"Папка с результатами: {RESULTS_DIR}")

# Проверка существования файлов
print("\nПРОВЕРКА ФАЙЛОВ:")
required_files = [
    os.path.join(DATA_DIR, TRAIN_FILE),
    os.path.join(DATA_DIR, TEST_FILE),
    os.path.join(DATA_DIR, SCALER_FILE)
]

for file_path in required_files:
    if os.path.exists(file_path):
        print(f"✓ Найден: {file_path}")
    else:
        print(f"✗ Отсутствует: {file_path}")