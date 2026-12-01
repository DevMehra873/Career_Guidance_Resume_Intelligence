import os
from dotenv import load_dotenv
from google import genai

load_dotenv(override=True)


def get_gemini_client():
    api_key = os.getenv("GEMINI_API_KEY")
    if not api_key:
        raise ValueError("GEMINI_API_KEY not found in .env file.")
    return genai.Client(api_key=api_key)


def generate_ai_suggestions(candidate_profile, skill_gap_report=None):
    """
    Uses Google Gemini to generate personalized resume improvements,
    project rewrites, a professional summary, skill recommendations,
    and a learning roadmap based on the candidate's extracted profile.
    """
    try:
        client = get_gemini_client()

        skills = candidate_profile.get("skills", [])
        sections = candidate_profile.get("sections", {})

        gap_text = ""
        if skill_gap_report:
            missing = skill_gap_report.get("missing_skills", [])
            matched = skill_gap_report.get("matched_skills", [])
            gap_text = (
                f"\nJob Match Context:\n"
                f"- Matched Skills: {matched}\n"
                f"- Missing Skills: {missing}\n"
            )

        prompt = f"""
You are a professional career coach and resume reviewer.
Analyze the candidate profile below and provide clear, actionable feedback.

Candidate Skills: {skills}
Resume Sections: {sections}
{gap_text}

Provide the following 5 sections:
1. Professional Summary: Write a concise 3-4 line professional summary tailored to this candidate.
2. Resume Improvements: Suggest specific, practical improvements to structure, wording, and clarity.
3. Rewritten Project Descriptions: Rewrite the candidate's project descriptions to sound more professional and impact-focused. STRICT RULE: Do NOT invent any new metrics, tools, or achievements not present in the original text.
4. Recommended Skills to Learn: Suggest 4-6 relevant technical or analytical skills to learn next.
5. Personalized Learning Roadmap: Provide a step-by-step 4-week learning roadmap for those skills.
"""

        response = client.models.generate_content(
            model="gemini-3.8-flash",
            contents=prompt,
        )
        return response.text

    except Exception as e:
        return f"[AI Suggestions Error] Could not generate suggestions: {e}"