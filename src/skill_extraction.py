import re

from src.text_preprocessing import preprocess_text


# 1. Define our skill taxonomy
SKILL_TAXONOMY = {
    "programming_languages": {
        "Python": ["python"],
        "Java": ["java"],
        "C++": ["c++"],
        "C#": ["c#"],
        "JavaScript": ["javascript", "js"],
        "TypeScript": ["typescript"],
        "R": ["r"],
        "SQL": ["sql"],
    },

    "data_and_ml": {
        "Machine Learning": ["machine learning", "ml"],
        "Deep Learning": ["deep learning"],
        "Natural Language Processing": [
            "natural language processing", "nlp"
        ],
        "Scikit-learn": ["scikit-learn", "sklearn"],
        "TensorFlow": ["tensorflow"],
        "PyTorch": ["pytorch"],
        "Pandas": ["pandas"],
        "NumPy": ["numpy"],
        "Data Analysis": ["data analysis", "data analytics"],
        "Data Visualization": ["data visualization"],
    },

    "databases": {
        "MySQL": ["mysql"],
        "PostgreSQL": ["postgresql", "postgres"],
        "MongoDB": ["mongodb"],
        "SQLite": ["sqlite"],
    },

    "web_and_tools": {
        "HTML": ["html"],
        "CSS": ["css"],
        "React": ["react", "react.js"],
        "Node.js": ["node.js", "nodejs"],
        "Git": ["git"],
        "GitHub": ["github"],
        "Docker": ["docker"],
        "Linux": ["linux"],
    },

    "soft_skills": {
        "Communication": ["communication", "communicating"],
        "Leadership": ["leadership", "leading"],
        "Teamwork": ["teamwork", "team working"],
        "Problem Solving": [
            "problem solving", "problem-solving"
        ],
        "Critical Thinking": ["critical thinking"],
    }
}


# 2. Extract skills from text
def extract_skills(text):
    """Extract skills grouped by taxonomy category."""

    found_skills = {}

    for category, skills in SKILL_TAXONOMY.items():
        matched = []

        for skill, aliases in skills.items():
            for alias in aliases:

                # Match whole words or phrases
                pattern = (
                    r"(?<!\w)"
                    + re.escape(alias)
                    + r"(?!\w)"
                )

                if re.search(pattern, text, re.IGNORECASE):
                    matched.append(skill)
                    break

        if matched:
            found_skills[category] = matched

    return found_skills


# 3. Build the candidate profile
def build_candidate_profile(parsed_resume):
    """Build a structured profile from parsed resume data."""

    raw_text = parsed_resume.get("raw_text", "")
    sections = parsed_resume.get("sections", {})

    # Extract skills from the entire resume
    skills = extract_skills(raw_text)

    # Preprocess resume text
    processed = preprocess_text(raw_text)

    # Create structured profile
    profile = {
        "skills": skills,
        "sections": sections,
        "cleaned_text": processed["cleaned_text"],
        "tokens": processed["tokens"],
    }

    return profile