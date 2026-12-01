from pathlib import Path

import joblib
from sklearn.metrics.pairwise import cosine_similarity


# --------------------------------------------------
# 1. Define project paths
# --------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parent.parent

MODEL_PATH = PROJECT_ROOT / "models" / "career_model.joblib"


# --------------------------------------------------
# 2. Define a skill taxonomy with aliases
# --------------------------------------------------

SKILL_TAXONOMY = {
    "Python": ["python"],
    "SQL": ["sql", "structured query language"],
    "Excel": ["excel", "microsoft excel"],
    "Pandas": ["pandas"],
    "NumPy": ["numpy"],
    "Machine Learning": [
        "machine learning",
        "ml",
    ],
    "Deep Learning": [
        "deep learning",
    ],
    "Natural Language Processing": [
        "natural language processing",
        "nlp",
    ],
    "Power BI": [
        "power bi",
        "powerbi",
    ],
    "Tableau": [
        "tableau",
    ],
    "TensorFlow": [
        "tensorflow",
    ],
    "PyTorch": [
        "pytorch",
    ],
    "Statistics": [
        "statistics",
        "statistical analysis",
    ],
    "Data Analysis": [
        "data analysis",
        "data analytics",
    ],
    "Data Visualization": [
        "data visualization",
        "data viz",
    ],
    "Git": [
        "git",
        "github",
    ],
    "Java": [
        "java",
    ],
    "C++": [
        "c++",
    ],
    "C#": [
        "c#",
    ],
    "JavaScript": [
        "javascript",
        "js",
    ],
    "HTML": [
        "html",
    ],
    "CSS": [
        "css",
    ],
    "Scikit-learn": [
        "scikit-learn",
        "sklearn",
    ],
    "MongoDB": [
        "mongodb",
    ],
    "MySQL": [
        "mysql",
    ],
    "PostgreSQL": [
        "postgresql",
        "postgres",
    ],
}


# --------------------------------------------------
# 3. Read job description
# --------------------------------------------------

def load_job_description(file_path=None, pasted_text=None):
    """Load JD text from a file or directly from text."""

    if pasted_text and pasted_text.strip():
        return pasted_text.strip()

    if file_path:
        file_path = Path(file_path)

        if not file_path.exists():
            raise FileNotFoundError(
                f"JD file not found: {file_path}"
            )

        if file_path.suffix.lower() != ".txt":
            raise ValueError(
                "This module currently accepts .txt files."
            )

        return file_path.read_text(
            encoding="utf-8"
        ).strip()

    raise ValueError(
        "Provide a JD file path or pasted text."
    )


# --------------------------------------------------
# 4. Extract skills from text
# --------------------------------------------------

def extract_skills_from_text(text):
    """Find known skills and aliases in text."""

    text = str(text).lower()
    found_skills = []

    for skill, aliases in SKILL_TAXONOMY.items():

        for alias in aliases:

            if alias.lower() in text:
                found_skills.append(skill)
                break

    return sorted(set(found_skills))


# --------------------------------------------------
# 5. Compare candidate skills and JD skills
# --------------------------------------------------

def generate_skill_gap(candidate_text, jd_text):
    """Compare skills found in candidate and JD text."""

    candidate_skills = set(
        extract_skills_from_text(candidate_text)
    )

    jd_skills = set(
        extract_skills_from_text(jd_text)
    )

    matched_skills = sorted(
        candidate_skills.intersection(jd_skills)
    )

    missing_skills = sorted(
        jd_skills.difference(candidate_skills)
    )

    extra_skills = sorted(
        candidate_skills.difference(jd_skills)
    )

    return {
        "candidate_skills": sorted(candidate_skills),
        "required_skills": sorted(jd_skills),
        "matched_skills": matched_skills,
        "missing_skills": missing_skills,
        "extra_skills": extra_skills,
    }


# --------------------------------------------------
# 6. Compute TF-IDF cosine similarity
# --------------------------------------------------

def compute_similarity(candidate_text, jd_text):
    """Compare candidate and JD using saved TF-IDF model."""

    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            "Career model not found. "
            "Complete Step 4 and train the model first."
        )

    artifacts = joblib.load(MODEL_PATH)

    vectorizer = artifacts["vectorizer"]

    # Transform both texts into the same vector space
    vectors = vectorizer.transform(
        [candidate_text, jd_text]
    )

    score = cosine_similarity(
        vectors[0:1],
        vectors[1:2],
    )[0][0]

    return float(score)


# --------------------------------------------------
# 7. Generate the complete report
# --------------------------------------------------

def analyze_job_match(
    candidate_profile,
    file_path=None,
    pasted_text=None,
):
    """Generate a complete skill-gap and similarity report."""

    jd_text = load_job_description(
        file_path=file_path,
        pasted_text=pasted_text,
    )

    candidate_text = str(candidate_profile)

    if not candidate_text.strip():
        raise ValueError(
            "Candidate profile text is empty."
        )

    skill_report = generate_skill_gap(
        candidate_text,
        jd_text,
    )

    score = compute_similarity(
        candidate_text,
        jd_text,
    )

    skill_report["similarity_score"] = score

    return skill_report


# --------------------------------------------------
# 8. Display report
# --------------------------------------------------

def print_report(report):
    """Print the skill-gap report in readable format."""

    print("\n===== JOB MATCH REPORT =====")

    print("\nMatched Skills:")

    if report["matched_skills"]:
        for skill in report["matched_skills"]:
            print(f"- {skill}")
    else:
        print("- None found")

    print("\nMissing Skills:")

    if report["missing_skills"]:
        for skill in report["missing_skills"]:
            print(f"- {skill}")
    else:
        print("- None found")

    print("\nOther Candidate Skills:")

    if report["extra_skills"]:
        for skill in report["extra_skills"]:
            print(f"- {skill}")
    else:
        print("- None found")

    print(
        "\nText Similarity Score: "
        f"{report['similarity_score']:.4f}"
    )

    print("==========================\n")