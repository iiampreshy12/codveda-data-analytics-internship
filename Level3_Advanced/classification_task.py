import pandas as pd

train_df = pd.read_csv("churn-bigml-80.csv")
test_df = pd.read_csv("churn-bigml-20.csv")

print (train_df.head())
print(train_df.shape, test_df.shape)
print(train_df['Churn'].value_counts())
print(train_df.dtypes)

from sklearn.preprocessing import LabelEncoder

# Encode categorical columns
le_intl = LabelEncoder()
le_vmail = LabelEncoder()
le_state = LabelEncoder()

for df in [train_df, test_df]:
    df['International plan'] = le_intl.fit_transform(df['International plan'])
    df['Voice mail plan'] = le_vmail.fit_transform(df['Voice mail plan'])
    df['State'] = le_state.fit_transform(df['State'])

# Separate features and target
X_train = train_df.drop('Churn', axis=1)
y_train = train_df['Churn']
X_test = test_df.drop('Churn', axis=1)
y_test = test_df['Churn']

print(X_train.dtypes)
print(X_train.head())

from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score

# Scale features (helps logistic regression especially)
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# Define models
models = {
    "Decision Tree": DecisionTreeClassifier(random_state=42),
    "Logistic Regression": LogisticRegression(max_iter=1000, random_state=42),
    "Random Forest": RandomForestClassifier(random_state=42)
}

# Train and evaluate each model
results = []
for name, model in models.items():
    if name == "Logistic Regression":
        model.fit(X_train_scaled, y_train)
        y_pred = model.predict(X_test_scaled)
    else:
        model.fit(X_train, y_train)
        y_pred = model.predict(X_test)

    acc = accuracy_score(y_test, y_pred)
    prec = precision_score(y_test, y_pred)
    rec = recall_score(y_test, y_pred)
    f1 = f1_score(y_test, y_pred)

    results.append({"Model": name, "Accuracy": acc, "Precision": prec, "Recall": rec, "F1-score": f1})
    print(f"\n{name}")
    print(f"Accuracy: {acc:.4f}, Precision: {prec:.4f}, Recall: {rec:.4f}, F1: {f1:.4f}")

results_df = pd.DataFrame(results)
print("\n", results_df)

from sklearn.model_selection import GridSearchCV

param_grid = {
    'n_estimators': [100, 200],
    'max_depth': [None, 10, 20],
    'min_samples_split': [2, 5]
}

grid_search = GridSearchCV(RandomForestClassifier(random_state=42), param_grid, cv=5, scoring='f1', n_jobs=-1)
grid_search.fit(X_train, y_train)

print("Best parameters:", grid_search.best_params_)
print("Best F1 score:", grid_search.best_score_)

# Evaluate tuned model on test set
best_model = grid_search.best_estimator_
y_pred_best = best_model.predict(X_test)
print("Tuned Random Forest - Accuracy:", accuracy_score(y_test, y_pred_best))
print("Tuned Random Forest - F1:", f1_score(y_test, y_pred_best))