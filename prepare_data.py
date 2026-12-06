import pandas as pd
import numpy as np
import joblib
from features import build_features
from sklearn.model_selection import train_test_split, StratifiedKFold, GridSearchCV
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.dummy import DummyClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
from sklearn.base import clone


# Load subscriber data
subscribers = pd.read_csv("data/clean/subscribers.csv")

# Build recharge features using the shared function
recharge_features = build_features(
    subscribers["subscriber_id"].tolist()
)

# Join recharge features with subscriber data
model_data = subscribers.merge(
    recharge_features,
    on="subscriber_id",
    how="left"
)

# Fill missing recharge counts with zero
model_data["n_success_6m"] = (
    model_data["n_success_6m"].fillna(0)
)

model_data["n_failed_6m"] = (
    model_data["n_failed_6m"].fillna(0)
)

# Save the modelling table
model_data.to_csv("data/clean/modeling_table.csv", index=False)

print("Modelling table created!")
print("Shape:", model_data.shape)
print("Missing recency values:", model_data["recency_days"].isna().sum())
print("Churn distribution:")
print(model_data["churned"].value_counts())


# Split data into training, validation and test sets

X = model_data.drop(
    columns=[
        "subscriber_id",
        "churned",
        "closure_request_logged",
        "next_cycle_recharge_inr"
    ]
)

y = model_data["churned"]

# First, separate the test set (20%)
X_remaining, X_test, y_remaining, y_test = train_test_split(
    X, y,
    test_size=0.20,
    stratify=y,
    random_state=42
)

# Split remaining data into training and validation
X_train, X_val, y_train, y_val = train_test_split(
    X_remaining, y_remaining,
    test_size=0.25,
    stratify=y_remaining,
    random_state=42
)

print("\nDATA SPLIT REPORT")
print("Training rows:", len(X_train))
print("Validation rows:", len(X_val))
print("Testing rows:", len(X_test))

print("\nChurn distribution:")
print("Training:", y_train.value_counts().to_dict())
print("Validation:", y_val.value_counts().to_dict())
print("Testing:", y_test.value_counts().to_dict())


from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder

# Identify numerical and categorical columns
numeric_cols = X_train.select_dtypes(include=["number"]).columns.tolist()
categorical_cols = X_train.select_dtypes(exclude=["number"]).columns.tolist()

# Numerical preprocessing
numeric_pipeline = Pipeline([
    ("imputer", SimpleImputer(strategy="median")),
    ("scaler", StandardScaler())
])

# Categorical preprocessing
categorical_pipeline = Pipeline([
    ("imputer", SimpleImputer(strategy="most_frequent")),
    ("encoder", OneHotEncoder(handle_unknown="ignore"))
])

# Combine both pipelines
preprocessor = ColumnTransformer([
    ("num", numeric_pipeline, numeric_cols),
    ("cat", categorical_pipeline, categorical_cols)
])

# Fit only on training data
X_train_processed = preprocessor.fit_transform(X_train)

# Transform validation and test data
X_val_processed = preprocessor.transform(X_val)
X_test_processed = preprocessor.transform(X_test)

# Display preprocessing results
print("\nPREPROCESSING REPORT")
print("Numerical columns:", len(numeric_cols))
print("Categorical columns:", len(categorical_cols))
print("Output columns:", X_train_processed.shape[1])

age_index = numeric_cols.index("age")
tenure_index = numeric_cols.index("tenure_months")

fitted_numeric = preprocessor.named_transformers_["num"]

print(
    "Learned median age:",
    fitted_numeric.named_steps["imputer"].statistics_[age_index]
)

print(
    "Learned mean tenure:",
    fitted_numeric.named_steps["scaler"].mean_[tenure_index]
)

print(
    "Training transformed shape:",
    X_train_processed.shape
)


# PART B - TASK 4: BASELINE AND MODEL COMPARISON

# Majority class baseline
baseline = DummyClassifier(strategy="most_frequent")
baseline.fit(X_train, y_train)

baseline_pred = baseline.predict(X_val)

print("\nMAJORITY CLASS BASELINE")
print("Accuracy:", accuracy_score(y_val, baseline_pred))
print("Churn F1:", f1_score(y_val, baseline_pred, zero_division=0))


# Create model pipelines
logistic_model = Pipeline([
    ("preprocessor", clone(preprocessor)),
    ("classifier", LogisticRegression(max_iter=1000))
])

tree_model = Pipeline([
    ("preprocessor", clone(preprocessor)),
    ("classifier", DecisionTreeClassifier(random_state=42))
])

forest_model = Pipeline([
    ("preprocessor", clone(preprocessor)),
    ("classifier", RandomForestClassifier(
        n_estimators=100,
        random_state=42
    ))
])


# Train the models
models = {
    "Logistic Regression": logistic_model,
    "Decision Tree": tree_model,
    "Random Forest": forest_model
}

print("\nMODEL COMPARISON")

for name, model in models.items():

    model.fit(X_train, y_train)

    predictions = model.predict(X_val)

    train_predictions = model.predict(X_train)

    print("\n", name)
    print("Accuracy:", round(accuracy_score(y_val, predictions), 3))
    print("Precision:", round(precision_score(y_val, predictions, zero_division=0), 3))
    print("Recall:", round(recall_score(y_val, predictions, zero_division=0), 3))
    print("F1 Score:", round(f1_score(y_val, predictions, zero_division=0), 3))
    train_accuracy = accuracy_score(y_train, train_predictions)
    print("Training Accuracy:", round(train_accuracy, 3))

# Check Decision Tree overfitting
print("\nDECISION TREE DEPTH ANALYSIS")

for depth in range(1, 11):

    depth_model = Pipeline([
        ("preprocessor", clone(preprocessor)),
        ("classifier", DecisionTreeClassifier(
            max_depth=depth,
            random_state=42
        ))
    ])

    depth_model.fit(X_train, y_train)

    train_pred = depth_model.predict(X_train)
    val_pred = depth_model.predict(X_val)

    train_accuracy = accuracy_score(y_train, train_pred)
    val_f1 = f1_score(y_val, val_pred, zero_division=0)

    print(
        "Depth:", depth,
        "| Training Accuracy:", round(train_accuracy, 3),
        "| Validation F1:", round(val_f1, 3)
    )

# Cross-validation setup
cv = StratifiedKFold(
    n_splits=5,
    shuffle=True,
    random_state=42
)

print("\nCROSS-VALIDATION SETUP")
print("Number of folds:", cv.get_n_splits())


# Logistic Regression hyperparameter tuning

logistic_params = {
    "classifier__C": [0.01, 0.1, 1, 10, 100]
}

logistic_search = GridSearchCV(
    estimator=logistic_model,
    param_grid=logistic_params,
    scoring="f1",
    cv=cv,
    n_jobs=-1
)

logistic_search.fit(X_train, y_train)

print("\nLOGISTIC REGRESSION TUNING")
print("Best parameters:", logistic_search.best_params_)
print("Best CV F1:", round(logistic_search.best_score_, 3))

best_index = logistic_search.best_index_
print(
    "CV F1 standard deviation:",
    round(logistic_search.cv_results_["std_test_score"][best_index], 3)
)

# Random Forest hyperparameter tuning

forest_params = {
    "classifier__n_estimators": [50, 100, 150],
    "classifier__max_depth": [3, 4, 5, 6, 8],
    "classifier__max_features": [3, 4, 5]
}

forest_search = GridSearchCV(
    estimator=forest_model,
    param_grid=forest_params,
    scoring="f1",
    cv=cv,
    n_jobs=-1
)

forest_search.fit(X_train, y_train)

print("\nRANDOM FOREST TUNING")
print("Best parameters:", forest_search.best_params_)
print("Best CV F1:", round(forest_search.best_score_, 3))

best_index = forest_search.best_index_
print(
    "CV F1 standard deviation:",
    round(forest_search.cv_results_["std_test_score"][best_index], 3)
)

print("Total parameter combinations:", len(forest_search.cv_results_["params"]))
print("Total model fits:", len(forest_search.cv_results_["params"]) * 5)

# TASK 6: CHOOSE ALERT THRESHOLD BY COST

thresholds = np.arange(0.10, 0.901, 0.05)

tuned_models = {
    "Logistic Regression": logistic_search.best_estimator_,
    "Random Forest": forest_search.best_estimator_
}

selected_thresholds = {}

for model_name, model in tuned_models.items():

    validation_probabilities = model.predict_proba(X_val)[:, 1]

    threshold_results = []

    for threshold in thresholds:

        predictions = (validation_probabilities >= threshold).astype(int)

        false_negatives = sum((y_val == 1) & (predictions == 0))
        false_positives = sum((y_val == 0) & (predictions == 1))

        total_cost = (
            1200 * false_negatives +
            300 * false_positives
        )

        threshold_results.append({
            "threshold": threshold,
            "cost": total_cost
        })

    best_result = min(threshold_results, key=lambda x: x["cost"])

    selected_thresholds[model_name] = best_result["threshold"]

    print("\n", model_name)
    print("Best threshold:", best_result["threshold"])
    print("Lowest validation cost: INR", best_result["cost"])

# Select Random Forest as the final model

final_model = forest_search.best_estimator_
final_threshold = selected_thresholds["Random Forest"]

# Predict probabilities on test data
test_probabilities = final_model.predict_proba(X_test)[:, 1]

# Apply selected threshold
test_predictions = (test_probabilities >= final_threshold).astype(int)

# Calculate confusion matrix
from sklearn.metrics import confusion_matrix

tn, fp, fn, tp = confusion_matrix(
    y_test, test_predictions
).ravel()

# Calculate evaluation metrics
precision = precision_score(y_test, test_predictions)
recall = recall_score(y_test, test_predictions)
f1 = f1_score(y_test, test_predictions)

test_cost = (1200 * fn) + (300 * fp)

print("\nFINAL RANDOM FOREST TEST RESULTS")
print("Selected threshold:", final_threshold)
print("True Negatives:", tn)
print("False Positives:", fp)
print("False Negatives:", fn)
print("True Positives:", tp)
print("Precision:", round(precision, 3))
print("Recall:", round(recall, 3))
print("F1 Score:", round(f1, 3))
print("Total test cost: INR", test_cost)

# Saving the final model

joblib.dump(final_model, "outputs/churn_model.joblib")

print("\nFinal model saved successfully!")

# RANDOM FOREST FEATURE IMPORTANCE

feature_names = final_model.named_steps["preprocessor"].get_feature_names_out()

importances = final_model.named_steps["classifier"].feature_importances_

importance_table = pd.DataFrame({
    "feature": feature_names,
    "importance": importances
})

importance_table = importance_table.sort_values(
    by="importance",
    ascending=False
)

print("\nTOP 5 RANDOM FOREST FEATURES")
print(importance_table.head(5))

# LOGISTIC REGRESSION COEFFICIENTS

best_logistic = logistic_search.best_estimator_

logistic_features = best_logistic.named_steps[
    "preprocessor"
].get_feature_names_out()

logistic_coefficients = best_logistic.named_steps[
    "classifier"
].coef_[0]

coefficient_table = pd.DataFrame({
    "feature": logistic_features,
    "coefficient": logistic_coefficients
})

coefficient_table["absolute_value"] = (
    coefficient_table["coefficient"].abs()
)

coefficient_table = coefficient_table.sort_values(
    by="absolute_value",
    ascending=False
)

print("\nTOP LOGISTIC REGRESSION COEFFICIENTS")
print(coefficient_table.head(5))

# VERIFY SAVED MODEL

loaded_model = joblib.load("outputs/churn_model.joblib")

loaded_predictions = (
    loaded_model.predict_proba(X_test)[:, 1] >= final_threshold
).astype(int)

print("\nMODEL RELOAD VERIFICATION")
print(
    "Predictions match:",
    np.array_equal(test_predictions, loaded_predictions)
)
# CREATE TEST SCORES CSV

test_scores = pd.DataFrame({
    "subscriber_id": model_data.loc[X_test.index, "subscriber_id"].values,
    "churn_probability": test_probabilities,
    "churned": test_predictions
})

test_scores.to_csv("outputs/test_scores.csv", index=False)

print("\nTEST SCORES CSV CREATED")
print("Rows:", len(test_scores))
print("Columns:", list(test_scores.columns))
print(test_scores.head())

