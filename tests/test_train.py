import pandas as pd
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report

def test_model_metrics():
    iris = load_iris()
    x = pd.DataFrame(iris.data, columns=iris.feature_names)
    y = iris.target

    X_train, X_test, y_train, y_test = train_test_split(x, y, test_size=0.3, random_state=42)

    model = DecisionTreeClassifier(max_depth=3, random_state=42)
    model.fit(X_train, y_train)

    y_pred = model.predict(X_test)
    
    accuracy = accuracy_score(y_test, y_pred)
    confusion = confusion_matrix(y_test, y_pred)
    class_report_dict = classification_report(y_test, y_pred, output_dict=True)

    assert accuracy >= 0.9, f"Expected accuracy >= 0.9, but got {accuracy}"
    
    assert confusion.shape == (3, 3), f"Expected a 3x3 confusion matrix, but got shape {confusion.shape}"
    
    for label in ['0', '1', '2']:
        assert label in class_report_dict, f"Class {label} missing from classification report"
        assert class_report_dict[label]['f1-score'] >= 0.85, f"F1-score for class {label} is too low"