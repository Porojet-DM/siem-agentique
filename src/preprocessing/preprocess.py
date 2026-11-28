
import numpy as np

from sklearn.preprocessing import OneHotEncoder, StandardScaler


def preprocess_data(X_train, X_test):

    # Identify categorical and numerical columns
    categorical_cols = ['proto', 'service', 'state']

    numerical_cols = X_train.select_dtypes(
        include=['number']
    ).columns

    # Check required categorical columns
    missing_cols = [
        col for col in categorical_cols
        if col not in X_train.columns or col not in X_test.columns
    ]

    if missing_cols:
        raise ValueError(
            f"Missing categorical columns: {missing_cols}"
        )

    # Encode categorical features
    encoder = OneHotEncoder(
        handle_unknown='ignore',
        sparse_output=False
    )

    X_train_encoded = encoder.fit_transform(
        X_train[categorical_cols]
    )

    X_test_encoded = encoder.transform(
        X_test[categorical_cols]
    )

    # Combine numerical and encoded features
    X_train_final = np.concatenate(
        [X_train[numerical_cols].values, X_train_encoded],
        axis=1
    )

    X_test_final = np.concatenate(
        [X_test[numerical_cols].values, X_test_encoded],
        axis=1
    )

    # Scale features
    scaler = StandardScaler()

    X_train_scaled = scaler.fit_transform(X_train_final)

    X_test_scaled = scaler.transform(X_test_final)

    return X_train_scaled, X_test_scaled, encoder, scaler
