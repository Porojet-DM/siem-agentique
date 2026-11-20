
import pandas as pd

from src.models.naive_bayes import (
    train_naive_bayes,
    predict_naive_bayes
)

from src.models.logistic_regression import (
    train_logistic_regression,
    predict_logistic_regression
)

from src.preprocessing.preprocess import preprocess_data

from src.results.evaluation import evaluate_model


# ==========================================
# 1. Load Datasets
# ==========================================

train_data = pd.read_csv(
    "data/UNSW_NB15_training-set.csv"
)

test_data = pd.read_csv(
    "data/UNSW_NB15_testing-set.csv"
)

print("Training dataset:", train_data.shape)
print("Testing dataset:", test_data.shape)


# ==========================================
# 2. Remove Unnecessary Columns
# ==========================================

train_data = train_data.drop(
    columns=['id', 'attack_cat']
)

test_data = test_data.drop(
    columns=['id', 'attack_cat']
)


# ==========================================
# 3. Separate Features and Target
# ==========================================

X_train = train_data.drop(columns=['label'])
y_train = train_data['label']

X_test = test_data.drop(columns=['label'])
y_test = test_data['label']


# ==========================================
# 4. Preprocessing
# ==========================================

X_train_processed, X_test_processed, encoder, scaler = preprocess_data(
    X_train,
    X_test
)

print("\nPreprocessing completed!")
print("Training features:", X_train_processed.shape)
print("Testing features:", X_test_processed.shape)


# ==========================================
# 5. Train Naive Bayes
# ==========================================

nb_model = train_naive_bayes(
    X_train_processed,
    y_train
)

y_pred_nb, y_prob_nb = predict_naive_bayes(
    nb_model,
    X_test_processed
)

print("\nNaive Bayes training completed!")


# ==========================================
# 6. Train Logistic Regression
# ==========================================

lr_model = train_logistic_regression(
    X_train_processed,
    y_train
)

y_pred_lr, y_prob_lr = predict_logistic_regression(
    lr_model,
    X_test_processed
)

print("\nLogistic Regression training completed!")


# ==========================================
# 7. Evaluate Both Models
# ==========================================

evaluate_model(
    y_test,
    y_pred_nb,
    "Naive Bayes"
)

evaluate_model(
    y_test,
    y_pred_lr,
    "Logistic Regression"
)


# ==========================================
# 8. Create Agent 1 Results
# ==========================================

agent1_results = pd.DataFrame({
    'prediction': y_pred_lr,
    'attack_probability': y_prob_lr,
    'agent': 'Agent 1'
})

agent1_results['prediction'] = agent1_results['prediction'].map({
    0: 'Normal',
    1: 'Attack'
})


# ==========================================
# 9. Export Results
# ==========================================

agent1_results.to_csv(
    'data/agent1_results_from_main.csv',
    index=False
)

print("\nAgent 1 results exported successfully!")

print("\nFirst 5 Agent 1 predictions:")
print(agent1_results.head())
