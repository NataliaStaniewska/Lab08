import os
from datetime import datetime
import shutil

import pandas as pd
import joblib

from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score

from airflow import DAG
from airflow.operators.python import PythonOperator


DATA_PATH = "/opt/airflow/data/new_data.csv"
MODEL_DIR = "/opt/airflow/models"
PRODUCTION_MODEL_PATH = "/opt/airflow/models/production/production_model.pkl"


def check_data():
    df = pd.read_csv(DATA_PATH)

    print("Podgląd danych:")
    print(df.head())

    print("Liczba rekordów:")
    print(len(df))

    print("Kolumny:")
    print(df.columns.tolist())


def train_model():
    df = pd.read_csv(DATA_PATH)

    X = df[["feature_1", "feature_2"]]
    y = df["target"]

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.25,
        random_state=42
    )


    new_model = RandomForestClassifier(random_state=42)
    new_model.fit(X_train, y_train)

    new_predictions = new_model.predict(X_test)
    new_accuracy = accuracy_score(y_test, new_predictions)

    print(f"Accuracy nowego modelu: {new_accuracy}")


    os.makedirs(MODEL_DIR, exist_ok=True)
    os.makedirs(os.path.dirname(PRODUCTION_MODEL_PATH), exist_ok=True)


    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    new_model_path = f"{MODEL_DIR}/random_forest_model_{timestamp}.pkl"

    joblib.dump(new_model, new_model_path)

    print(f"Nowy model zapisano jako: {new_model_path}")

    # Porównanie z modelem produkcyjnym
    if os.path.exists(PRODUCTION_MODEL_PATH):
        old_model = joblib.load(PRODUCTION_MODEL_PATH)

        old_predictions = old_model.predict(X_test)
        old_accuracy = accuracy_score(y_test, old_predictions)

        print(f"Accuracy starego modelu produkcyjnego: {old_accuracy}")

        if new_accuracy > old_accuracy:
            shutil.copy2(new_model_path, PRODUCTION_MODEL_PATH)
            print("Nowy model jest lepszy. Model produkcyjny został podmieniony.")
        else:
            print("Nowy model nie jest lepszy. Pozostaje tylko jako wersja archiwalna.")
    else:
        shutil.copy2(new_model_path, PRODUCTION_MODEL_PATH)
        print("Brak starego modelu produkcyjnego. Nowy model został ustawiony jako produkcyjny.")


with DAG(
    dag_id="train_model_dag",
    description="DAG do trenowania modelu ML na nowych danych",
    start_date=datetime(2026, 1, 1),
    schedule="@daily",
    catchup=False,
) as dag:

    check_data_task = PythonOperator(
        task_id="check_data",
        python_callable=check_data
    )

    train_model_task = PythonOperator(
        task_id="train_model",
        python_callable=train_model
    )

    check_data_task >> train_model_task