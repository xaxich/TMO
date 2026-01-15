
import pandas as pd
import numpy as np
import joblib
import time
import re
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import cross_val_score, GridSearchCV
import xgboost as xgb
import lightgbm as lgb
from config import MODEL_PARAMS, MODELS_DIR, RANDOM_STATE


def clean_feature_names(feature_names):
    """
    Очистка названий признаков для LightGBM
    """
    cleaned = []
    for name in feature_names:
        # Убираем специальные символы
        cleaned_name = re.sub(r'[\[\]{}()<>.,;:!?@#$%^&*+=|/\\\'"`~-]', '_', str(name))
        # Убираем двойные подчеркивания
        cleaned_name = re.sub(r'_+', '_', cleaned_name)
        # Убираем подчеркивания в начале/конце
        cleaned_name = cleaned_name.strip('_')
        # Если имя пустое, даем generic имя
        if not cleaned_name:
            cleaned_name = 'feature'
        cleaned.append(cleaned_name)
    return cleaned


def create_baseline(X_train, y_train):
    """
    Создание baseline-модели
    """
    print("\n1. СОЗДАНИЕ BASELINE МОДЕЛИ")

    dummy = DummyClassifier(strategy='stratified', random_state=RANDOM_STATE)
    dummy.fit(X_train, y_train)

    # Оценка baseline
    dummy_scores = cross_val_score(dummy, X_train, y_train,
                                   cv=3, scoring='roc_auc', n_jobs=-1)  # Уменьшили cv для скорости

    print(f"   Baseline ROC-AUC (CV): {dummy_scores.mean():.4f} (±{dummy_scores.std():.4f})")

    return dummy


def train_initial_models(X_train, y_train, sample_size=50000):
    """
    Обучение нескольких моделей для сравнения
    """
    print("\n2. ОБУЧЕНИЕ И СРАВНЕНИЕ МОДЕЛЕЙ")

    # Для больших данных - используем подвыборку для быстрого сравнения
    if len(X_train) > sample_size:
        print(f"   Используем подвыборку {sample_size} для быстрого сравнения...")
        indices = np.random.choice(len(X_train), sample_size, replace=False)
        X_train_sample = X_train.iloc[indices] if hasattr(X_train, 'iloc') else X_train[indices]
        y_train_sample = y_train.iloc[indices] if hasattr(y_train, 'iloc') else y_train[indices]
    else:
        X_train_sample = X_train
        y_train_sample = y_train

    # Для LightGBM нужно очистить названия признаков
    if hasattr(X_train_sample, 'columns'):
        feature_names = X_train_sample.columns.tolist()
        cleaned_names = clean_feature_names(feature_names)

        # Создаем копию с очищенными названиями
        if isinstance(X_train_sample, pd.DataFrame):
            X_train_clean = X_train_sample.copy()
            X_train_clean.columns = cleaned_names
        else:
            X_train_clean = X_train_sample
    else:
        X_train_clean = X_train_sample

    models = {
        'RandomForest': RandomForestClassifier(
            n_estimators=50,  # Уменьшили для скорости
            max_depth=10,
            random_state=RANDOM_STATE,
            n_jobs=-1
        ),
        'XGBoost': xgb.XGBClassifier(
            n_estimators=50,  # Уменьшили для скорости
            max_depth=5,
            random_state=RANDOM_STATE,
            eval_metric='logloss',
            use_label_encoder=False
        ),
        'LogisticRegression': LogisticRegression(
            random_state=RANDOM_STATE,
            max_iter=500,  # Уменьшили для скорости
            solver='saga'  # Более быстрый solver
        )
    }

    results = {}

    for name, model in models.items():
        print(f"\n   Модель: {name}")
        start_time = time.time()

        try:
            # Для LightGBM используем очищенные данные
            if name == 'LightGBM':
                train_data = X_train_clean
            else:
                train_data = X_train_sample

            # Кросс-валидация с меньшим количеством фолдов для скорости
            cv_scores = cross_val_score(model, train_data, y_train_sample,
                                        cv=3, scoring='roc_auc', n_jobs=-1)

            # Обучение на всей выборке
            model.fit(train_data, y_train_sample)

            training_time = time.time() - start_time

            results[name] = {
                'model': model,
                'cv_mean': cv_scores.mean(),
                'cv_std': cv_scores.std(),
                'time': training_time
            }

            print(f"     ROC-AUC: {cv_scores.mean():.4f} (±{cv_scores.std():.4f})")
            print(f"     Время обучения: {training_time:.2f} сек")

        except Exception as e:
            print(f"     Ошибка при обучении {name}: {str(e)[:100]}...")
            results[name] = {
                'model': None,
                'cv_mean': 0,
                'cv_std': 0,
                'time': 0,
                'error': str(e)
            }

    return results


def select_best_models(results, top_n=2):
    """
    Выбор лучших моделей для оптимизации
    """
    print("\n3. ВЫБОР ЛУЧШИХ МОДЕЛЕЙ")

    # Фильтруем только успешные модели
    successful_models = {k: v for k, v in results.items()
                         if v['model'] is not None and v['cv_mean'] > 0}

    if not successful_models:
        print("   Нет успешно обученных моделей!")
        return {}

    # Сортируем по ROC-AUC
    sorted_results = sorted(successful_models.items(),
                            key=lambda x: x[1]['cv_mean'],
                            reverse=True)

    print("   Рейтинг моделей:")
    for i, (name, metrics) in enumerate(sorted_results, 1):
        print(f"     {i}. {name}: ROC-AUC = {metrics['cv_mean']:.4f}")

    # Выбираем топ-N моделей
    best_models = {}
    for name, metrics in sorted_results[:top_n]:
        best_models[name] = metrics

    if best_models:
        print(f"\n   Для оптимизации выбраны: {list(best_models.keys())}")
    else:
        print("   Не удалось выбрать модели для оптимизации")

    return best_models


def optimize_hyperparameters(best_models, X_train, y_train):
    """
    Оптимизация гиперпараметров (упрощенная версия)
    """
    print("\n4. ОПТИМИЗАЦИЯ ГИПЕРПАРАМЕТРОВ")

    if not best_models:
        print("   Нет моделей для оптимизации")
        return {}

    # Для больших данных используем упрощенную оптимизацию
    if len(X_train) > 100000:
        print("   Используем быструю оптимизацию (GridSearch с cv=2)...")
        cv_value = 2
    else:
        cv_value = 3

    optimized_models = {}

    for name, metrics in best_models.items():
        if name in MODEL_PARAMS and metrics['model'] is not None:
            print(f"\n   Оптимизация {name}...")

            try:
                grid_search = GridSearchCV(
                    metrics['model'],
                    MODEL_PARAMS[name],
                    cv=cv_value,
                    scoring='roc_auc',
                    n_jobs=-1,
                    verbose=0  # Убираем подробный вывод
                )

                # Используем подвыборку для оптимизации
                if len(X_train) > 50000:
                    indices = np.random.choice(len(X_train), 50000, replace=False)
                    X_opt = X_train.iloc[indices] if hasattr(X_train, 'iloc') else X_train[indices]
                    y_opt = y_train.iloc[indices] if hasattr(y_train, 'iloc') else y_train[indices]
                else:
                    X_opt = X_train
                    y_opt = y_train

                grid_search.fit(X_opt, y_opt)

                optimized_models[name] = {
                    'model': grid_search.best_estimator_,
                    'best_params': grid_search.best_params_,
                    'best_score': grid_search.best_score_
                }

                print(f"     Лучшие параметры: {grid_search.best_params_}")
                print(f"     Лучший ROC-AUC: {grid_search.best_score_:.4f}")

            except Exception as e:
                print(f"     Ошибка оптимизации {name}: {str(e)[:100]}...")
                # Используем модель с параметрами по умолчанию
                optimized_models[name] = {
                    'model': metrics['model'],
                    'best_params': {},
                    'best_score': metrics['cv_mean']
                }

    return optimized_models


def train_final_model(optimized_models, X_train, y_train):
    """
    Обучение финальной модели
    """
    print("\n5. ОБУЧЕНИЕ ФИНАЛЬНОЙ МОДЕЛИ")

    if not optimized_models:
        print("   Нет оптимизированных моделей")

        # Создаем простую RandomForest модель
        print("   Создаем простую RandomForest модель...")
        rf_model = RandomForestClassifier(
            n_estimators=100,
            max_depth=15,
            random_state=RANDOM_STATE,
            n_jobs=-1
        )
        rf_model.fit(X_train, y_train)

        # Сохраняем модель
        model_path = f"{MODELS_DIR}/randomforest_final.pkl"
        joblib.dump(rf_model, model_path)

        return {
            'name': 'RandomForest',
            'model': rf_model,
            'path': model_path,
            'params': {'n_estimators': 100, 'max_depth': 15}
        }

    # Выбираем лучшую модель
    best_model_name = max(optimized_models.items(),
                          key=lambda x: x[1]['best_score'])[0]
    best_model_info = optimized_models[best_model_name]

    print(f"   Лучшая модель: {best_model_name}")
    print(f"   Лучший ROC-AUC: {best_model_info['best_score']:.4f}")

    # Переобучаем на всей выборке
    final_model = best_model_info['model']

    print(f"   Обучение на всей выборке ({len(X_train)} samples)...")
    final_model.fit(X_train, y_train)

    # Сохраняем модель
    model_path = f"{MODELS_DIR}/{best_model_name}_final.pkl"
    joblib.dump(final_model, model_path)
    print(f"   Модель сохранена: {model_path}")

    return {
        'name': best_model_name,
        'model': final_model,
        'path': model_path,
        'params': best_model_info['best_params']
    }