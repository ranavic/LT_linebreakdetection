# train.py
import joblib
import pandas as pd
import os
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.metrics import classification_report, confusion_matrix
from data_prep import load_csv, compute_features

# --- Bug Fix: Make paths relative to the script's location ---
SCRIPT_DIR = os.path.dirname(os.path.realpath(__file__))
# load data - change path to your sample
df = load_csv(os.path.join(SCRIPT_DIR, "data", "fake_sample.csv"))
df = compute_features(df)

# features and labels
FEATURES = ['v_imbalance','i_total','i_pct_drop','i_rolling_std','v_mean','last_gasp']
X = df[FEATURES].fillna(0)
y = (df['label'] == 'fault').astype(int)  # 1=fault, 0=normal

# split (stratify if possible)
X_train, X_test, y_train, y_test = train_test_split(X, y, stratify=y, random_state=42)

# --- Hyperparameter Tuning with GridSearchCV ---
# Define the parameter grid to search
param_grid = {
    'n_estimators': [100, 200],
    'max_depth': [10, 20, None],
    'min_samples_leaf': [1, 2, 4]
}

# Instantiate the grid search model
# We use F1-score as the metric because it's good for imbalanced datasets
grid_search = GridSearchCV(
    estimator=RandomForestClassifier(random_state=42, class_weight='balanced'),
    param_grid=param_grid,
    cv=3,  # 3-fold cross-validation
    scoring='f1',
    n_jobs=-1,  # Use all available CPU cores
    verbose=2
)

# Fit the grid search to the data
print("Starting hyperparameter tuning with GridSearchCV...")
grid_search.fit(X_train, y_train)

# Get the best model
best_clf = grid_search.best_estimator_

print("\nBest parameters found:")
print(grid_search.best_params_)

# evaluate
print("\nEvaluating the best model found by GridSearchCV:")
pred = best_clf.predict(X_test)
print(classification_report(y_test, pred))
print("Confusion Matrix:\n", confusion_matrix(y_test, pred))

# save model + metadata
MODEL_PATH = os.path.join(SCRIPT_DIR, "models", "fault_detector_v1.pkl")
# --- Bug Fix: Ensure the output directory exists before saving ---
os.makedirs(os.path.dirname(MODEL_PATH), exist_ok=True)
joblib.dump({'model': best_clf, 'features': FEATURES}, MODEL_PATH)
print(f"\nModel saved to {MODEL_PATH}")