
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score,
    f1_score, roc_auc_score, confusion_matrix,
    roc_curve, precision_recall_curve,
    classification_report
)
from config import RESULTS_DIR
import os


def evaluate_model(model, X_test, y_test, baseline_model=None):
    """
    Полная оценка модели
    """
    print("\n" + "=" * 60)
    print("ОЦЕНКА КАЧЕСТВА МОДЕЛИ")
    print("=" * 60)

    # Предсказания
    y_pred = model.predict(X_test)
    y_pred_proba = model.predict_proba(X_test)[:, 1]

    # Расчет метрик
    metrics = calculate_metrics(y_test, y_pred, y_pred_proba)

    print("\nМЕТРИКИ КАЧЕСТВА:")
    print(f"  Accuracy:  {metrics['accuracy']:.4f}")
    print(f"  Precision: {metrics['precision']:.4f}")
    print(f"  Recall:    {metrics['recall']:.4f}")
    print(f"  F1-Score:  {metrics['f1']:.4f}")
    print(f"  ROC-AUC:   {metrics['roc_auc']:.4f}")

    # Сравнение с baseline
    if baseline_model:
        baseline_pred_proba = baseline_model.predict_proba(X_test)[:, 1]
        baseline_auc = roc_auc_score(y_test, baseline_pred_proba)
        improvement = ((metrics['roc_auc'] - baseline_auc) / baseline_auc) * 100
        print(f"\nСРАВНЕНИЕ С BASELINE:")
        print(f"  Baseline ROC-AUC: {baseline_auc:.4f}")
        print(f"  Улучшение: {improvement:.2f}%")

    # Подробный отчет
    print("\nКЛАССИФИКАЦИОННЫЙ ОТЧЕТ:")
    print(classification_report(y_test, y_pred, target_names=['Class 0', 'Class 1']))

    # Визуализации
    create_evaluation_plots(y_test, y_pred, y_pred_proba, metrics)

    return metrics


def calculate_metrics(y_true, y_pred, y_pred_proba):
    """
    Расчет всех метрик
    """
    return {
        'accuracy': accuracy_score(y_true, y_pred),
        'precision': precision_score(y_true, y_pred),
        'recall': recall_score(y_true, y_pred),
        'f1': f1_score(y_true, y_pred),
        'roc_auc': roc_auc_score(y_true, y_pred_proba)
    }


def create_evaluation_plots(y_true, y_pred, y_pred_proba, metrics):
    """
    Создание графиков для оценки
    """
    fig, axes = plt.subplots(2, 3, figsize=(15, 10))

    # 1. ROC-кривая
    fpr, tpr, thresholds = roc_curve(y_true, y_pred_proba)
    axes[0, 0].plot(fpr, tpr, label=f'ROC curve (AUC = {metrics["roc_auc"]:.3f})', linewidth=2)
    axes[0, 0].plot([0, 1], [0, 1], 'k--', label='Random classifier')
    axes[0, 0].set_xlabel('False Positive Rate')
    axes[0, 0].set_ylabel('True Positive Rate')
    axes[0, 0].set_title('ROC Curve')
    axes[0, 0].legend()
    axes[0, 0].grid(True, alpha=0.3)

    # 2. Precision-Recall кривая
    precision, recall, _ = precision_recall_curve(y_true, y_pred_proba)
    axes[0, 1].plot(recall, precision, label='Precision-Recall curve', linewidth=2)
    axes[0, 1].set_xlabel('Recall')
    axes[0, 1].set_ylabel('Precision')
    axes[0, 1].set_title('Precision-Recall Curve')
    axes[0, 1].legend()
    axes[0, 1].grid(True, alpha=0.3)

    # 3. Матрица ошибок
    cm = confusion_matrix(y_true, y_pred)
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', ax=axes[0, 2])
    axes[0, 2].set_xlabel('Predicted')
    axes[0, 2].set_ylabel('Actual')
    axes[0, 2].set_title('Confusion Matrix')

    # 4. Сравнение метрик
    metric_names = ['Accuracy', 'Precision', 'Recall', 'F1-Score']
    metric_values = [metrics['accuracy'], metrics['precision'],
                     metrics['recall'], metrics['f1']]

    bars = axes[1, 0].bar(metric_names, metric_values, color=['blue', 'green', 'orange', 'red'])
    axes[1, 0].set_ylabel('Score')
    axes[1, 0].set_title('Metrics Comparison')
    axes[1, 0].set_ylim([0, 1])

    # Добавляем значения на столбцы
    for bar, value in zip(bars, metric_values):
        height = bar.get_height()
        axes[1, 0].text(bar.get_x() + bar.get_width() / 2., height + 0.02,
                        f'{value:.3f}', ha='center', va='bottom')

    # 5. Распределение вероятностей
    axes[1, 1].hist(y_pred_proba[y_true == 0], bins=30, alpha=0.7, label='Class 0', color='blue')
    axes[1, 1].hist(y_pred_proba[y_true == 1], bins=30, alpha=0.7, label='Class 1', color='red')
    axes[1, 1].set_xlabel('Predicted Probability')
    axes[1, 1].set_ylabel('Frequency')
    axes[1, 1].set_title('Probability Distribution by Class')
    axes[1, 1].legend()
    axes[1, 1].grid(True, alpha=0.3)

    # 6. Порог классификации
    thresholds = np.arange(0.1, 1.0, 0.1)
    f1_scores = []

    for threshold in thresholds:
        y_pred_thresh = (y_pred_proba >= threshold).astype(int)
        f1_scores.append(f1_score(y_true, y_pred_thresh))

    axes[1, 2].plot(thresholds, f1_scores, marker='o', linewidth=2)
    axes[1, 2].set_xlabel('Classification Threshold')
    axes[1, 2].set_ylabel('F1-Score')
    axes[1, 2].set_title('F1-Score vs Threshold')
    axes[1, 2].grid(True, alpha=0.3)

    plt.tight_layout()

    # Сохранение графиков
    plot_path = os.path.join(RESULTS_DIR, 'model_evaluation.png')
    plt.savefig(plot_path, dpi=150, bbox_inches='tight')
    plt.close()

    print(f"\nГрафики сохранены: {plot_path}")