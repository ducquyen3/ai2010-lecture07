"""Buổi 7: phân loại Iris theo hoạt động đề cương, không cần tải dữ liệu mạng."""
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix

def main():
    iris = load_iris()
    x_train, x_test, y_train, y_test = train_test_split(
        iris.data, iris.target, test_size=0.25, random_state=42, stratify=iris.target)
    # Fit cả bộ chuẩn hóa và mô hình chỉ trên tập huấn luyện.
    model = make_pipeline(StandardScaler(), LogisticRegression(max_iter=300))
    model.fit(x_train, y_train)
    predicted = model.predict(x_test)
    print('Train / test:', len(x_train), len(x_test))
    print('Accuracy:', accuracy_score(y_test, predicted))
    print('Confusion matrix (rows=true, columns=predicted):')
    print(confusion_matrix(y_test, predicted))
    print('Classes:', iris.target_names)
    print('A single split is an illustration, not a general performance guarantee.')

if __name__ == '__main__':
    main()
