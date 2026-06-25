import pandas as pd
import mlflow
import mlflow.sklearn

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score

# Cargar datos
df = pd.read_csv("data/raw/openrate_mock.csv")

# Codificar variables categóricas
for col in ["site", "campaign_type", "device_os", "segment"]:
    df[col] = LabelEncoder().fit_transform(df[col])

# Variables predictoras
X = df.drop(columns=["target_opened"])

# Variable objetivo
y = df["target_opened"]

# División entrenamiento/prueba
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

# Crear experimento
mlflow.set_experiment("OpenRatePrediction")

# ==========================
# Modelo 1: Random Forest
# ==========================

with mlflow.start_run(run_name="RandomForest"):

    rf_model = RandomForestClassifier(
        n_estimators=100,
        random_state=42
    )

    rf_model.fit(X_train, y_train)

    rf_pred = rf_model.predict(X_test)

    rf_accuracy = accuracy_score(y_test, rf_pred)

    mlflow.log_param("model", "RandomForest")
    mlflow.log_param("n_estimators", 100)

    mlflow.log_metric("accuracy", rf_accuracy)

    mlflow.sklearn.log_model(
        rf_model,
        name="random_forest_model"
    )

    print(f"Random Forest Accuracy: {rf_accuracy:.4f}")

# ==========================
# Modelo 2: Logistic Regression
# ==========================

with mlflow.start_run(run_name="LogisticRegression"):

    lr_model = LogisticRegression(
        max_iter=1000
    )

    lr_model.fit(X_train, y_train)

    lr_pred = lr_model.predict(X_test)

    lr_accuracy = accuracy_score(y_test, lr_pred)

    mlflow.log_param("model", "LogisticRegression")

    mlflow.log_metric("accuracy", lr_accuracy)

    mlflow.sklearn.log_model(
        lr_model,
        name="logistic_regression_model"
    )

    print(f"Logistic Regression Accuracy: {lr_accuracy:.4f}")

# Comparación final

print("\nComparación de modelos")
print("----------------------")
print(f"Random Forest:      {rf_accuracy:.4f}")
print(f"Logistic Regression:{lr_accuracy:.4f}")

if rf_accuracy > lr_accuracy:
    print("Mejor modelo: Random Forest")
else:
    print("Mejor modelo: Logistic Regression")