
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import json
import joblib
from config import RESULTS_DIR
import os


def analyze_feature_importance(model, feature_names, top_n=20):
    """
    Анализ важности признаков
    """
    print("\n" + "=" * 60)
    print("АНАЛИЗ ВАЖНОСТИ ПРИЗНАКОВ")
    print("=" * 60)

    importance_df = None

    # Проверяем разные типы моделей
    if hasattr(model, 'feature_importances_'):
        # Для RandomForest, XGBoost, LightGBM
        importances = model.feature_importances_

        importance_df = pd.DataFrame({
            'feature': feature_names,
            'importance': importances
        }).sort_values('importance', ascending=False)

    elif hasattr(model, 'coef_'):
        # Для линейных моделей (LogisticRegression)
        importances = np.abs(model.coef_[0])

        importance_df = pd.DataFrame({
            'feature': feature_names,
            'importance': importances,
            'coefficient': model.coef_[0]
        }).sort_values('importance', ascending=False)

    if importance_df is not None:
        print(f"\nТОП-{top_n} ВАЖНЫХ ПРИЗНАКОВ:")
        print(importance_df.head(top_n).to_string())

        # Визуализация
        plot_feature_importance(importance_df.head(top_n))

        return importance_df
    else:
        print("   Модель не поддерживает анализ важности признаков")
        return None


def plot_feature_importance(importance_df):
    """
    Визуализация важности признаков
    """
    plt.figure(figsize=(10, 8))

    # Горизонтальная bar chart
    bars = plt.barh(range(len(importance_df)),
                    importance_df['importance'].values,
                    align='center')

    plt.yticks(range(len(importance_df)),
               importance_df['feature'].values)
    plt.xlabel('Importance')
    plt.title('Top Feature Importances')
    plt.gca().invert_yaxis()  # Самый важный признак сверху

    # Цветовая градация
    for i, bar in enumerate(bars):
        bar.set_color(plt.cm.viridis(i / len(bars)))

    plt.tight_layout()

    # Сохранение
    plot_path = os.path.join(RESULTS_DIR, 'feature_importance.png')
    plt.savefig(plot_path, dpi=150, bbox_inches='tight')
    plt.close()

    print(f"\nГрафик важности признаков сохранен: {plot_path}")


def generate_final_report(model_info, metrics, feature_importance, X_test_shape):
    """
    Генерация финального отчета
    """
    print("\n" + "=" * 60)
    print("ФИНАЛЬНЫЙ ОТЧЕТ")
    print("=" * 60)

    report = {
        'project': 'Binary Classification Pipeline',
        'model': {
            'name': model_info['name'],
            'parameters': model_info['params'] if 'params' in model_info else None,
            'path': model_info['path']
        },
        'data': {
            'test_set_size': X_test_shape[0],
            'num_features': X_test_shape[1],
            'scaler_used': True
        },
        'performance': {
            'accuracy': float(metrics['accuracy']),
            'precision': float(metrics['precision']),
            'recall': float(metrics['recall']),
            'f1_score': float(metrics['f1']),
            'roc_auc': float(metrics['roc_auc'])
        },
        'feature_importance': {
            'top_features': feature_importance.head(10).to_dict('records')
            if feature_importance is not None else None
        },
        'conclusions': generate_conclusions(metrics),
        'recommendations': generate_recommendations(metrics)
    }

    # Сохранение отчета
    report_path = os.path.join(RESULTS_DIR, 'final_report.json')
    with open(report_path, 'w', encoding='utf-8') as f:
        json.dump(report, f, indent=4, ensure_ascii=False)

    print(f"\nОтчет сохранен: {report_path}")

    # Вывод ключевых выводов
    print("\n" + "=" * 60)
    print("КЛЮЧЕВЫЕ ВЫВОДЫ:")
    print("=" * 60)

    for i, conclusion in enumerate(report['conclusions'], 1):
        print(f"{i}. {conclusion}")

    print("\nРЕКОМЕНДАЦИИ:")
    for i, recommendation in enumerate(report['recommendations'], 1):
        print(f"{i}. {recommendation}")

    return report


def generate_conclusions(metrics):
    """
    Генерация выводов на основе метрик
    """
    conclusions = []

    # Оценка ROC-AUC
    auc = metrics['roc_auc']
    if auc >= 0.9:
        conclusions.append("Модель демонстрирует отличное качество классификации")
    elif auc >= 0.8:
        conclusions.append("Модель показывает очень хорошее качество")
    elif auc >= 0.7:
        conclusions.append("Модель имеет удовлетворительное качество")
    elif auc >= 0.6:
        conclusions.append("Модель требует улучшения")
    else:
        conclusions.append("Качество модели неудовлетворительное")

    # Анализ баланса precision/recall
    precision = metrics['precision']
    recall = metrics['recall']

    if abs(precision - recall) < 0.1:
        conclusions.append("Модель хорошо сбалансирована между precision и recall")
    elif precision > recall + 0.1:
        conclusions.append("Модель более консервативна (выше precision)")
    else:
        conclusions.append("Модель более чувствительна (выше recall)")

    # Общая оценка
    if metrics['f1'] >= 0.8:
        conclusions.append("Общая производительность модели высокая")
    elif metrics['f1'] >= 0.6:
        conclusions.append("Общая производительность модели средняя")
    else:
        conclusions.append("Общая производительность модели низкая")

    return conclusions


def generate_recommendations(metrics):
    """
    Генерация рекомендаций
    """
    recommendations = []

    if metrics['roc_auc'] < 0.7:
        recommendations.append("Рассмотреть другие алгоритмы (нейронные сети, ансамбли)")
        recommendations.append("Провести feature engineering для создания новых признаков")
        recommendations.append("Увеличить объем обучающих данных")

    if metrics['precision'] < 0.7:
        recommendations.append("Настроить порог классификации для улучшения precision")

    if metrics['recall'] < 0.7:
        recommendations.append("Рассмотреть методы oversampling для улучшения recall")

    recommendations.append("Провести A/B тестирование модели на реальных данных")
    recommendations.append("Регулярно переобучать модель на новых данных")
    recommendations.append("Внедрить мониторинг дрейфа данных")

    return recommendations