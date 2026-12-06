
import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LinearRegression, Ridge, Lasso
from sklearn.model_selection import GridSearchCV
import joblib
from sklearn.linear_model import Ridge, Lasso
from sklearn.metrics import r2_score, mean_absolute_error, mean_squared_error

# Load clean subscriber data
subscribers = pd.read_csv("data/clean/subscribers.csv")

# Select features for correlation analysis
correlation_features = subscribers[
    [
        "hours_watched_per_week",
        "hd_hours_per_week",
        "sports_hours_per_week",
        "channels_watched"
    ]
]

# Calculate correlation matrix
correlation_matrix = correlation_features.corr()

print("\nCORRELATION MATRIX")
print(correlation_matrix.round(3))

# Find pairs with absolute correlation >= 0.90
print("\nHIGHLY CORRELATED FEATURE PAIRS")

for i in range(len(correlation_matrix.columns)):
    for j in range(i + 1, len(correlation_matrix.columns)):

        correlation = correlation_matrix.iloc[i, j]

        if abs(correlation) >= 0.90:
            print(
                correlation_matrix.columns[i],
                "<->",
                correlation_matrix.columns[j],
                ":",
                round(correlation, 3)
            )

import pandas as pd
import numpy as np

# Load clean subscriber data
subscribers = pd.read_csv("data/clean/subscribers.csv")

# Select features for correlation analysis
correlation_features = subscribers[
    [
        "hours_watched_per_week",
        "hd_hours_per_week",
        "sports_hours_per_week",
        "channels_watched"
    ]
]

# Calculate correlation matrix
correlation_matrix = correlation_features.corr()

print("\nCORRELATION MATRIX")
print(correlation_matrix.round(3))

# Find pairs with absolute correlation >= 0.90
print("\nHIGHLY CORRELATED FEATURE PAIRS")

for i in range(len(correlation_matrix.columns)):
    for j in range(i + 1, len(correlation_matrix.columns)):

        correlation = correlation_matrix.iloc[i, j]

        if abs(correlation) >= 0.90:
            print(
                correlation_matrix.columns[i],
                "<->",
                correlation_matrix.columns[j],
                ":",
                round(correlation, 3)
            )


from sklearn.model_selection import train_test_split

# Use only subscribers who have not churned
active_subscribers = subscribers[
    subscribers["churned"] == 0
].copy()

active_subscribers = active_subscribers.dropna(
    subset=["next_cycle_recharge_inr"]
)

# Select the seven input features
feature_columns = [
    "monthly_recharge_inr",
    "tenure_months",
    "hours_watched_per_week",
    "hd_hours_per_week",
    "sports_hours_per_week",
    "channels_watched",
    "support_calls_90d"
]

X = active_subscribers[feature_columns]

# Target variable
y = active_subscribers["next_cycle_recharge_inr"]

# Split into training and testing data
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42
)

print("\nSPEND MODEL DATA SPLIT")
print("Training rows:", len(X_train))
print("Testing rows:", len(X_test))
print("Number of features:", X_train.shape[1])


# LINEAR REGRESSION BASELINE

linear_model = Pipeline([
    ("scaler", StandardScaler()),
    ("model", LinearRegression())
])

linear_model.fit(X_train, y_train)

linear_predictions = linear_model.predict(X_test)

linear_r2 = r2_score(y_test, linear_predictions)
linear_mae = mean_absolute_error(y_test, linear_predictions)
linear_rmse = np.sqrt(mean_squared_error(y_test, linear_predictions))

print("\nLINEAR REGRESSION RESULTS")
print("Test R2:", round(linear_r2, 3))
print("Test MAE:", round(linear_mae, 2))
print("Test RMSE:", round(linear_rmse, 2))

# RIDGE AND LASSO REGRESSION

ridge_pipeline = Pipeline([
    ("scaler", StandardScaler()),
    ("model", Ridge())
])

lasso_pipeline = Pipeline([
    ("scaler", StandardScaler()),
    ("model", Lasso(max_iter=10000))
])

# Alpha values to test
alpha_values = [0.001, 0.01, 0.1, 0.5, 1, 2, 3, 10, 30, 100]

# Ridge hyperparameter tuning
ridge_search = GridSearchCV(
    ridge_pipeline,
    param_grid={"model__alpha": alpha_values},
    scoring="r2",
    cv=5,
    n_jobs=-1
)

ridge_search.fit(X_train, y_train)

# Lasso hyperparameter tuning
lasso_search = GridSearchCV(
    lasso_pipeline,
    param_grid={"model__alpha": alpha_values},
    scoring="r2",
    cv=5,
    n_jobs=-1
)

lasso_search.fit(X_train, y_train)

print("\nRIDGE RESULTS")
print("Best alpha:", ridge_search.best_params_)
print("Best CV R2:", round(ridge_search.best_score_, 3))

print("\nLASSO RESULTS")
print("Best alpha:", lasso_search.best_params_)
print("Best CV R2:", round(lasso_search.best_score_, 3))

# Evaluate tuned Ridge model
best_ridge = ridge_search.best_estimator_
joblib.dump(best_ridge, "outputs/ridge_model.joblib")
ridge_predictions = best_ridge.predict(X_test)

ridge_r2 = r2_score(y_test, ridge_predictions)
ridge_mae = mean_absolute_error(y_test, ridge_predictions)
ridge_rmse = np.sqrt(mean_squared_error(y_test, ridge_predictions))

# Evaluate tuned Lasso model
best_lasso = lasso_search.best_estimator_
lasso_predictions = best_lasso.predict(X_test)

lasso_r2 = r2_score(y_test, lasso_predictions)
lasso_mae = mean_absolute_error(y_test, lasso_predictions)
lasso_rmse = np.sqrt(mean_squared_error(y_test, lasso_predictions))

print("\nRIDGE TEST RESULTS")
print("Test R2:", round(ridge_r2, 3))
print("Test MAE:", round(ridge_mae, 2))
print("Test RMSE:", round(ridge_rmse, 2))

print("\nLASSO TEST RESULTS")
print("Test R2:", round(lasso_r2, 3))
print("Test MAE:", round(lasso_mae, 2))
print("Test RMSE:", round(lasso_rmse, 2))

# STABILITY EXPERIMENT

linear_coefficients = []
ridge_coefficients = []

hours_index = feature_columns.index("hours_watched_per_week")

for k in range(5):

    # Take an 80% sample of training data
    X_sample = X_train.sample(frac=0.8, random_state=k)
    y_sample = y_train.loc[X_sample.index]

    # Linear Regression pipeline
    linear_pipeline = Pipeline([
        ("scaler", StandardScaler()),
        ("model", LinearRegression())
    ])

    # Ridge Regression pipeline
    ridge_pipeline = Pipeline([
        ("scaler", StandardScaler()),
        ("model", Ridge(alpha=30))
    ])

    # Train both models
    linear_pipeline.fit(X_sample, y_sample)
    ridge_pipeline.fit(X_sample, y_sample)

    # Store hours_watched_per_week coefficients
    linear_coefficients.append(
        linear_pipeline.named_steps["model"].coef_[hours_index]
    )

    ridge_coefficients.append(
        ridge_pipeline.named_steps["model"].coef_[hours_index]
    )

# Calculate population standard deviation
linear_std = np.std(linear_coefficients, ddof=0)
ridge_std = np.std(ridge_coefficients, ddof=0)

print("\nSTABILITY EXPERIMENT")
print("Linear Regression coefficients:", linear_coefficients)
print("Ridge coefficients:", ridge_coefficients)

print("Linear Regression standard deviation:", round(linear_std, 2))
print("Ridge standard deviation:", round(ridge_std, 2))













