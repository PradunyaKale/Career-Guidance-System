import pickle
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, f1_score, top_k_accuracy_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder


SCORE_COLUMNS = [
    "math_score", "history_score", "physics_score", "chemistry_score",
    "biology_score", "english_score", "geography_score",
]
INPUT_COLUMNS = [
    "gender", "part_time_job", "absence_days", "extracurricular_activities",
    "weekly_self_study_hours", *SCORE_COLUMNS,
]
MODEL_PATH = Path(__file__).with_name("model.pkl")
DATA_PATH = Path(__file__).parent / "data" / "student-scores.csv"


def train_student_model():
    data = pd.read_csv(DATA_PATH)
    X = data[INPUT_COLUMNS]
    y = data["career_aspiration"]
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=42,
    )

    encode_gender = ColumnTransformer(
        [("gender", OneHotEncoder(handle_unknown="ignore"), ["gender"])],
        remainder="passthrough",
    )
    model = make_pipeline(
        encode_gender,
        RandomForestClassifier(class_weight="balanced_subsample", random_state=42),
    )
    model.fit(X_train, y_train)

    predictions = model.predict(X_test)
    metrics = {
        "Holdout rows": len(X_test),
        "Accuracy": accuracy_score(y_test, predictions),
        "Macro F1": f1_score(y_test, predictions, average="macro"),
        "Top-5 accuracy": top_k_accuracy_score(
            y_test, model.predict_proba(X_test), k=5, labels=model.classes_,
        ),
    }
    return model, metrics


def save_student_model(model, path=MODEL_PATH):
    path = Path(path)
    with NamedTemporaryFile(dir=path.parent, suffix=".tmp", delete=False) as file:
        temporary_path = Path(file.name)
        try:
            pickle.dump(model, file, protocol=pickle.HIGHEST_PROTOCOL)
            file.close()
            temporary_path.replace(path)
        finally:
            file.close()
            temporary_path.unlink(missing_ok=True)


def load_student_model(path=MODEL_PATH):
    with Path(path).open("rb") as file:
        return pickle.load(file)


def recommend_careers(model, gender, part_time_job, absence_days,
                      extracurricular_activities, weekly_self_study_hours,
                      math_score, history_score, physics_score, chemistry_score,
                      biology_score, english_score, geography_score):
    scores = [math_score, history_score, physics_score, chemistry_score,
              biology_score, english_score, geography_score]
    numeric_inputs = [absence_days, weekly_self_study_hours, *scores]
    if not gender or any(value is None for value in numeric_inputs):
        raise ValueError("Select a gender and enter all attendance, study, and subject scores.")
    gender = gender.strip().lower()
    if gender not in {"male", "female"}:
        raise ValueError("Select a gender from the form.")
    if not all(np.isfinite(value) for value in numeric_inputs):
        raise ValueError("Enter finite numeric values.")
    if absence_days < 0 or weekly_self_study_hours < 0:
        raise ValueError("Absence days and study hours must be zero or greater.")
    if any(not 0 <= score <= 100 for score in scores):
        raise ValueError("Subject scores must be between 0 and 100.")

    row = pd.DataFrame([[
        gender, bool(part_time_job), absence_days, bool(extracurricular_activities),
        weekly_self_study_hours, *scores,
    ]], columns=INPUT_COLUMNS)
    probabilities = model.predict_proba(row)[0]
    top_indices = np.argsort(-probabilities, kind="stable")[:5]
    return [(model.classes_[index], probabilities[index]) for index in top_indices]


def format_career_results(model, *inputs):
    try:
        recommendations = recommend_careers(model, *inputs)
    except ValueError as error:
        return str(error)
    return "\n".join(
        f"{index}. {career} ({probability:.2%})"
        for index, (career, probability) in enumerate(recommendations, start=1)
    )


if __name__ == "__main__":
    trained_model, holdout_metrics = train_student_model()
    save_student_model(trained_model)
    for metric, value in holdout_metrics.items():
        print(f"{metric}: {value:.4f}" if isinstance(value, float) else f"{metric}: {value}")
