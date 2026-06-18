import os
import argparse
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier, plot_tree
from sklearn.metrics import accuracy_score, confusion_matrix, ConfusionMatrixDisplay, classification_report

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--test-size', type=float, default=0.3)
    parser.add_argument('--random-state', type=int, default=42)
    args = parser.parse_args()

    iris = load_iris()
    x = pd.DataFrame(iris.data, columns=iris.feature_names)
    y = iris.target

    print(f'              ************************ ******************* *****************')
    print(iris.feature_names, iris.target_names)
    print(f'              ************************ ******************* *****************')
    print(f' ')

    X_train, X_test, y_train, y_test = train_test_split(
        x, y, test_size=args.test_size, random_state=args.random_state
    )

    model = DecisionTreeClassifier(random_state=args.random_state)
    model.fit(X_train, y_train)

    y_pred = model.predict(X_test)

    print(f'              ************************ ******************* *****************')
    print("Predictions", y_pred[:5])
    print("True labels:", y_test[:5])
    print(f'              ************************ ******************* *****************')
    print(f' ')

    accuracy = accuracy_score(y_test, y_pred)
    confusion = confusion_matrix(y_test, y_pred)
    classReport = classification_report(y_test, y_pred)

    importances = model.feature_importances_
    feature_score = pd.DataFrame({
        'Feature': x.columns,
        'Importance': importances
    }).sort_values(by='Importance', ascending=False)

    os.makedirs('outputs', exist_ok=True)

    plt.figure(figsize=(8, 4))
    sns.barplot(x='Importance', y='Feature', data=feature_score, hue='Feature', palette='viridis', legend=False)
    plt.title('Feature Importances in Iris Decision Tree')
    plt.xlabel('Importance Score')
    plt.ylabel('Features')
    plt.tight_layout()
    plt.savefig('outputs/feature_importances.png')
    plt.close()

    plt.figure(figsize=(6, 5))
    disp = ConfusionMatrixDisplay(confusion_matrix=confusion, display_labels=iris.target_names)
    disp.plot(cmap=plt.cm.Blues)
    
    plt.title(f"Confusion Matrix (Acc: {accuracy:.2f})")
    plt.tight_layout()
    plt.savefig('outputs/confusion_matrix.png')
    plt.close()

    plt.figure(figsize=(15, 10), dpi=150)
    plot_tree(
        model,
        feature_names=iris.feature_names,
        class_names=iris.target_names,
        filled=True,
        rounded=True,
        fontsize=10
    )
    plt.tight_layout()
    plt.savefig('outputs/decision_tree_layout.png')
    plt.close()

    print(f'              ************************ ******************* *****************')
    print("Accuracy:", accuracy)
    print(f'              ************************ ******************* *****************')
    print("Confusion:\n", confusion)
    print(f'              ************************ ******************* *****************')
    print(f' ')
    print(f'              ************************ ******************* *****************')
    print("Classification Report: \n", classReport)
    print(f'              ************************ ******************* *****************')
    print(feature_score)

if __name__ == '__main__':
    main()