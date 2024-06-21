from sklearn.model_selection import StratifiedKFold, GridSearchCV
from sklearn.metrics import f1_score
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import LabelEncoder


def perform_kfold_cv(model, X, y, k=5, parameters=None):
    """
    Perform K-Fold cross validation with optional hyperparameter tuning to avoid overfitting.
    """
    # Instantiate the Label Encoder
    le = LabelEncoder()

    # Fit transform on the target variable
    y = le.fit_transform(y)

    sfk = StratifiedKFold(n_splits=k)
    scores = []
    best_model = None
    vectorizer = TfidfVectorizer(min_df=3, max_df=0.95)

    for train_index, test_index in sfk.split(X, y):
        X_train, X_test = X.iloc[train_index], X.iloc[test_index]
        y_train, y_test = y[train_index], y[test_index]
        # Create a new TfidfVectorizer and fit_transform on only the training data

        X_train = vectorizer.fit_transform(X_train)

        # For the test data we only use transform as we do not want to fit on the test data
        X_test = vectorizer.transform(X_test)

        if parameters:
            grid_search = GridSearchCV(estimator=model, param_grid=parameters, cv=None)
            grid_search.fit(X_train, y_train)
            current_best_model = grid_search.best_estimator_
        else:
            current_best_model = model
            current_best_model.fit(X_train, y_train)

        predictions = current_best_model.predict(X_test)
        f1 = f1_score(y_test, predictions, average='macro')

        scores.append(f1)
        if best_model is None or f1 > max(scores):
            best_model = current_best_model

    best_model.fit(vectorizer.fit_transform(X), y)

    return scores, best_model, vectorizer
