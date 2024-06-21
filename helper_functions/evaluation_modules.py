from sklearn.metrics import classification_report
from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay
import matplotlib.pyplot as plt
from scikitplot.estimators import plot_learning_curve


def evaluate_model(model, X_test, y_test):
    y_pred = model.predict(X_test)
    cm = confusion_matrix(y_test, y_pred)
    print(classification_report(y_test, y_pred))
    ConfusionMatrixDisplay(cm, display_labels=model.classes_).plot()


def model_learning_curve(model, X_train, y_train, scoring="f1_macro", cv=3, n_jobs=-1):
    plot_learning_curve(model, X_train, y_train, scoring=scoring, cv=cv, n_jobs=n_jobs)
    plt.show()


