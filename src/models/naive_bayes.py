
from sklearn.naive_bayes import GaussianNB


def train_naive_bayes(X_train, y_train):
    """
    Train the Gaussian Naive Bayes model.
    """

    model = GaussianNB()

    model.fit(X_train, y_train)

    return model


def predict_naive_bayes(model, X_test):
    """
    Predict labels and attack probabilities.
    """

    predictions = model.predict(X_test)

    probabilities = model.predict_proba(X_test)[:, 1]

    return predictions, probabilities
