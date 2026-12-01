# AI-Powered Career Guidance & Resume Intelligence System

## Overview & Problem Statement
Figuring out which job roles fit your current skills—and what's missing from your resume for a specific job—can be confusing as a student or fresher.

I built this command-line Python application to automate that process. It reads a resume PDF, pulls out the candidate's skills and sections, recommends matching career paths using TF-IDF and Cosine Similarity, compares the resume against a job description to highlight skill gaps, and uses the Gemini API to give practical resume feedback and career advice.

## Objectives & Key Features
- **PDF Resume Parsing (`src/resume_parser.py`):** Checks that the uploaded file is a valid PDF, extracts the text with PyMuPDF, and splits it into sections like Education, Skills, Projects, Experience, and Certifications using regex.
- **Text Cleaning & Skill Extraction (`src/text_preprocessing.py`, `src/skill_extraction.py`):** Cleans up the raw text and matches both single-word and multi-word skills (like `scikit-learn` or `machine learning`) against a skill dictionary.
- **Career Recommendations (`src/career_recommendation.py`):** Uses TF-IDF and Cosine Similarity on `job_roles.csv` to rank the top 5 job roles that best match the resume.
- **Job Description Matching (`src/job_matching.py`):** Compares the resume against a `.txt` job description to show a similarity score, matched skills, and missing skills.
- **AI Resume Feedback (`src/ai_suggestions.py`):** Sends the extracted profile to Google Gemini to get a short professional summary, resume improvement tips, cleaner project descriptions (without making up fake achievements), skills to learn next, and a 4-week study plan.
- **Terminal Career Chatbot (`src/chatbot.py`):** A simple command-line chat loop where you can ask follow-up career or interview questions based on your own resume context.
- **Safe API Key Setup (`main.py`, `.env`):** Loads the Gemini API key from `.env` using `python-dotenv` so keys are never hardcoded.

## Tech Stack & Libraries
- **Language:** Python
- **PDF & NLP:** PyMuPDF (`fitz`), `re` (Regular Expressions), NLTK / spaCy
- **ML & Data:** Pandas, NumPy, Scikit-learn (`TfidfVectorizer`, `cosine_similarity`), Joblib
- **AI & Config:** `google-genai`, `python-dotenv`

## Dataset Details
- **`sample_data/job_roles.csv`:** A dataset of job roles with columns for `role_title`, `domain`, `required_skills`, `education_level`, and `role_description`. This is what the TF-IDF recommendation model uses to compare against resumes.
- **`sample_data/` test files:** Sample PDF resumes (`text_resume.pdf`, `sample_resume_1.pdf`, `sample_resume_2.pdf`, `sample_resume_3.pdf`) and sample job descriptions (`sample_jd.txt`, `jd_data_analyst.txt`, `jd_ml_engineer.txt`, `jd_python_developer.txt`) used for testing.

## How to Install & Set Up
1. Clone this repository and open the folder:

    git clone <YOUR_GITHUB_REPO_URL>
    cd Career_Guidance_Resume_Intelligence

2. Create and activate a virtual environment:

    python -m venv venv
    venv\Scripts\Activate.ps1

3. Install the dependencies:

    pip install -r requirements.txt

4. Add your API key:
   - Copy `.env.example` and rename the copy to `.env`.
   - Put your Gemini API key inside `.env` like this:

    GEMINI_API_KEY=your_api_key_here

## How to Run
Make sure your virtual environment is active, then run:

    python main.py

Then follow the prompts in the terminal:
1. Type the path to a resume PDF (for example, `sample_data/text_resume.pdf`).
2. Type `y` if you want to check against a job description, then enter the `.txt` path (for example, `sample_data/sample_jd.txt`).
3. Read the AI resume suggestions printed in the terminal.
4. Type `y` to open the chatbot, ask any questions you want, and type `exit` when you're done.

## Expected Output
When you run `python main.py`, the terminal outputs:
- The list of skills extracted from the resume
- A table of the top 5 recommended job roles and their similarity scores
- A job-match breakdown showing matched skills, missing skills, and the overall similarity score
- 5 sections of AI feedback (summary, resume tips, project rewrites, skills to learn, and a 4-week roadmap)
- Interactive answers from the chatbot tailored to your resume

## Screenshots & Test Results
- **For screenshots, that would be provided in a seperate folder
- **Same would be for screen recording whose YouTube link I would share here,
- Sreen recording 1- https://youtu.be/zhuf7jRtZJU
- Sreen recording 2- https://youtu.be/50Ssw0WOBd8
- Sreen recording 3- https://youtu.be/uvGtskeyw6Y

- Edit- It turns out that the Snip & Sketch tool in Windows doesn't automatically save the screenshots. Hence, I am unable to provide screenshots for my work. But, I have provided screen recordings for my work. 