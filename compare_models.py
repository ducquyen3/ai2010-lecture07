"""Phần mở rộng: hệ luật viết tay, hồi quy logistic và mạng nơ-ron trên Iris."""
import matplotlib

matplotlib.use('Agg')

import matplotlib.pyplot as plt
import numpy as np
from sklearn.datasets import load_iris
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import ConfusionMatrixDisplay, accuracy_score
from sklearn.model_selection import RepeatedStratifiedKFold, cross_val_score, train_test_split
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


def rule_predict(x):
    """Hệ luật IF-THEN. Cột 2 là dài cánh hoa, cột 3 là rộng cánh hoa (cm).

    Ngưỡng 2.5 và 1.75 là các ngưỡng quen thuộc của bộ Iris, do người viết
    đưa vào; chương trình không học chúng từ dữ liệu.
    """
    return np.where(x[:, 2] < 2.5, 0, np.where(x[:, 3] < 1.75, 1, 2))


def build_models():
    return {
        'Logistic regression': make_pipeline(
            StandardScaler(), LogisticRegression(max_iter=300)),
        'Neural network (4-8-3)': make_pipeline(
            StandardScaler(),
            MLPClassifier(hidden_layer_sizes=(8,), max_iter=3000, random_state=42)),
    }


def main():
    iris = load_iris()
    x_train, x_test, y_train, y_test = train_test_split(
        iris.data, iris.target, test_size=0.25, random_state=42, stratify=iris.target)

    predictions = {'Hand-written rules': rule_predict(x_test)}
    for name, model in build_models().items():
        predictions[name] = model.fit(x_train, y_train).predict(x_test)

    print('One split (38 test samples):')
    for name, predicted in predictions.items():
        correct = int((predicted == y_test).sum())
        print(f'  {name:<24} {accuracy_score(y_test, predicted):.4f} ({correct}/{len(y_test)})')

    # Đánh giá lặp lại để thấy kết quả phụ thuộc cách chia dữ liệu đến mức nào.
    folds = RepeatedStratifiedKFold(n_splits=5, n_repeats=10, random_state=42)
    print('Repeated 5-fold x 10 (mean +/- std):')
    rule_scores = [accuracy_score(iris.target[i], rule_predict(iris.data[i]))
                   for _, i in folds.split(iris.data, iris.target)]
    print(f'  {"Hand-written rules":<24} {np.mean(rule_scores):.4f} +/- {np.std(rule_scores):.4f}')
    for name, model in build_models().items():
        scores = cross_val_score(model, iris.data, iris.target, cv=folds)
        print(f'  {name:<24} {scores.mean():.4f} +/- {scores.std():.4f}')

    figure, axes = plt.subplots(1, len(predictions), figsize=(14, 4.2))
    for axis, (name, predicted) in zip(axes, predictions.items()):
        ConfusionMatrixDisplay.from_predictions(
            y_test, predicted, display_labels=iris.target_names,
            cmap='Blues', colorbar=False, ax=axis)
        axis.set_title(name)
    figure.tight_layout()
    figure.savefig('confusion_matrices.png', dpi=150)


if __name__ == '__main__':
    main()
