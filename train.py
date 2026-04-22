# Data handling
import pandas as pd
import numpy as np
import joblib

# Preprocessing
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler

# Models
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.linear_model import LinearRegression
from sklearn.tree import DecisionTreeRegressor
from sklearn.svm import SVR

# Evaluation & Tuning
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import RandomizedSearchCV, GridSearchCV

# ── 1. Load Data (relative path — no more hardcoded path) ──────────────
df = pd.read_csv("student_performance.csv")

# ── 2. Clean ───────────────────────────────────────────────────────────
df = df.drop_duplicates()
df = df.drop(columns=['student_id', 'final_score'], errors='ignore')

# ── 3. Encode Categoricals (save each encoder separately) ──────────────
categorical_cols = df.select_dtypes(include='object').columns
target = df.columns[-1]

encoders = {}
for col in categorical_cols:
    le = LabelEncoder()
    df[col] = le.fit_transform(df[col])
    encoders[col] = le                    # ← store each encoder

# ── 4. Features & Target ───────────────────────────────────────────────
X = df.drop(columns=[target])
y = df[target]
feature_names = list(X.columns)          # save as plain list

# ── 5. Train-Test Split ────────────────────────────────────────────────
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# ── 6. Scale ───────────────────────────────────────────────────────────
scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test  = scaler.transform(X_test)

# ── 7. Compare Models ──────────────────────────────────────────────────
models = {
    "Linear Regression":    LinearRegression(),
    "Decision Tree":        DecisionTreeRegressor(random_state=42),   # ← fixed
    "Random Forest":        RandomForestRegressor(random_state=42),   # ← fixed
    "Gradient Boosting":    GradientBoostingRegressor(random_state=42),
    "SVR":                  SVR()
}

results = {}
for name, model in models.items():
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)
    results[name] = {
        "MAE":  mean_absolute_error(y_test, y_pred),
        "RMSE": np.sqrt(mean_squared_error(y_test, y_pred)),   # ← RMSE not MSE
        "R2":   r2_score(y_test, y_pred)
    }

print(pd.DataFrame(results).T.sort_values(by="R2", ascending=False))

# ── 8. Hyperparameter Tuning ───────────────────────────────────────────
param_dist = {
    'n_estimators':     [50, 100, 200],
    'max_depth':        [None, 10, 20],
    'min_samples_split':[2, 5],
    'min_samples_leaf': [1, 2]
}

random_search = RandomizedSearchCV(
    RandomForestRegressor(random_state=42),
    param_dist, n_iter=10, cv=5,
    scoring='r2', n_jobs=-1, random_state=42
)
random_search.fit(X_train, y_train)

param_grid = {
    'n_estimators':     [100, 200],
    'max_depth':        [10, None],
    'min_samples_split':[2, 5]
}

grid_search = GridSearchCV(
    RandomForestRegressor(random_state=42),
    param_grid, cv=5, scoring='r2', n_jobs=-1
)
grid_search.fit(X_train, y_train)
best_model = grid_search.best_estimator_

# ── 9. Final Evaluation ────────────────────────────────────────────────
y_pred = best_model.predict(X_test)
print("MAE: ",  mean_absolute_error(y_test, y_pred))
print("RMSE:",  np.sqrt(mean_squared_error(y_test, y_pred)))
print("R2:  ",  r2_score(y_test, y_pred))

# ── 10. Save Everything ────────────────────────────────────────────────
joblib.dump(best_model,    'student_model.pkl')
joblib.dump(scaler,        'scaler.pkl')
joblib.dump(feature_names, 'feature_names.pkl')
joblib.dump(encoders,      'encoders.pkl')       # ← new: save all encoders

print("All files saved successfully!")