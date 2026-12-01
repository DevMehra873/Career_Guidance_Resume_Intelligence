from pathlib import Path

import joblib
import pandas as pd

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity


# Define project paths
PROJECT_ROOT = Path(__file__).resolve().parent.parent

DATA_PATH = PROJECT_ROOT / "sample_data" / "job_roles.csv"
MODEL_DIR = PROJECT_ROOT / "models"
MODEL_PATH = MODEL_DIR / "career_model.joblib"


# 1. Prepare text documents for job roles
def prepare_role_text(row):
    """Combine important fields of a job role into one document."""

    fields = [
        row.get("role_title", ""),
        row.get("domain", ""),
        row.get("required_skills", ""),
        row.get("education_level", ""),
        row.get("role_description", ""),
    ]

    return " ".join(str(field) for field in fields)


# 2. Train and save the recommendation model
def train_recommendation_model(csv_path=DATA_PATH):
    """Fit TF-IDF on job roles and save model artifacts."""

    csv_path = Path(csv_path)

    if not csv_path.exists():
        raise FileNotFoundError(
            f"Job roles CSV not found: {csv_path}"
        )

    roles = pd.read_csv(csv_path)

    required_columns = [
        "role_title",
        "domain",
        "required_skills",
        "education_level",
        "role_description",
    ]

    missing_columns = [
        column for column in required_columns
        if column not in roles.columns
    ]

    if missing_columns:
        raise ValueError(
            f"Missing CSV columns: {missing_columns}"
        )

    if roles.empty:
        raise ValueError("The job roles CSV is empty.")

    # Prepare text for every role
    roles["role_text"] = roles.apply(
        prepare_role_text, axis=1
    )

    # Fit TF-IDF
    vectorizer = TfidfVectorizer(
        stop_words="english"
    )

    role_matrix = vectorizer.fit_transform(
        roles["role_text"]
    )

    # Save model artifacts
    MODEL_DIR.mkdir(parents=True, exist_ok=True)

    artifacts = {
        "vectorizer": vectorizer,
        "role_matrix": role_matrix,
        "roles": roles,
    }

    joblib.dump(artifacts, MODEL_PATH)

    print("Recommendation model trained and saved.")
    print(f"Saved to: {MODEL_PATH}")

    return artifacts


# 3. Convert candidate profile into text
def candidate_to_text(profile):
    """Convert a structured candidate profile into text."""

    parts = []

    # Include cleaned resume text
    parts.append(profile.get("cleaned_text", ""))

    # Include extracted skills
    skills = profile.get("skills", {})

    for category, skill_list in skills.items():
        parts.append(category)

        if isinstance(skill_list, list):
            parts.extend(skill_list)
        else:
            parts.append(str(skill_list))

    # Include resume sections
    sections = profile.get("sections", {})

    for section_name, section_text in sections.items():
        parts.append(section_name)
        parts.append(str(section_text))

    # Include tokens
    tokens = profile.get("tokens", [])

    if isinstance(tokens, list):
        parts.extend(tokens)

    return " ".join(str(part) for part in parts)


# 4. Recommend the best matching roles
def recommend_roles(profile, top_n=5):
    """Rank job roles by cosine similarity to candidate."""

    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            "Model not found. Train the model first."
        )

    artifacts = joblib.load(MODEL_PATH)

    vectorizer = artifacts["vectorizer"]
    role_matrix = artifacts["role_matrix"]
    roles = artifacts["roles"]

    # Convert candidate profile into text
    candidate_text = candidate_to_text(profile)

    if not candidate_text.strip():
        raise ValueError("Candidate profile is empty.")

    # Transform candidate into the same vector space
    candidate_vector = vectorizer.transform(
        [candidate_text]
    )

    # Calculate cosine similarity
    scores = cosine_similarity(
        candidate_vector, role_matrix
    ).flatten()

    # Rank roles from highest to lowest
    ranked_indices = scores.argsort()[::-1]

    top_n = max(0, min(top_n, len(roles)))

    results = roles.iloc[
        ranked_indices[:top_n]
    ].copy()

    results["similarity_score"] = scores[
        ranked_indices[:top_n]
    ]

    return results[
        [
            "role_title",
            "domain",
            "required_skills",
            "similarity_score",
        ]
    ].reset_index(drop=True)