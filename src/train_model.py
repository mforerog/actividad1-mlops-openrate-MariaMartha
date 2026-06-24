import pandas as pd
import mlflow
import mlflow.sklearn

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score

# Leer datos
df = pd.read_csv("data/raw/openrate_mock.csv")

# Convertir variables categóricas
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

# Configurar MLflow
mlflow.set_experiment("OpenRatePrediction")

with mlflow.start_run():

    model = RandomForestClassifier(
        n_estimators=100,
        random_state=42
    )

    model.fit(X_train, y_train)

    predictions = model.predict(X_test)

    accuracy = accuracy_score(y_test, predictions)

    mlflow.log_param("n_estimators", 100)
    mlflow.log_metric("accuracy", accuracy)

    mlflow.sklearn.log_model(
        model,
        artifact_path="random_forest_model"
    )

    print(f"Accuracy: {accuracy:.4f}")