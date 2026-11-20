
from sklearn.linear_model import LogisticRegression


def train_logistic_regression(X_train, y_train):
    """
    Train the Logistic Regression model.
    """

    model = LogisticRegression(max_iter=1000)

    model.fit(X_train, y_train)

    return model


def predict_logistic_regression(model, X_test):
    """
    Predict labels and attack probabilities.
    """

    predictions = model.predict(X_test)

    probabilities = model.predict_proba(X_test)[:, 1]

    return predictions, probabilities
