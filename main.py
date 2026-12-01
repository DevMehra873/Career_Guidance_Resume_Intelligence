import os
from src.resume_parser import parse_resume
from src.skill_extraction import build_candidate_profile
from src.career_recommendation import recommend_roles
from src.job_matching import analyze_job_match
from src.ai_suggestions import generate_ai_suggestions
from src.chatbot import run_career_chatbot


def main():
    print("=" * 60)
    print("  AI-Powered Career Guidance & Resume Intelligence System")
    print("=" * 60)

    # 1. Get and validate resume PDF path
    resume_path = input("\nEnter path to resume PDF (e.g., sample_data/text_resume.pdf): ").strip()
    if not os.path.isfile(resume_path) or not resume_path.lower().endswith(".pdf"):
        print("[Error] Please provide a valid existing .pdf file path.")
        return

    try:
        # 2. Parse resume & extract candidate profile
        print("\n[1/4] Parsing resume and extracting skills...")
        parsed_resume = parse_resume(resume_path)
        candidate_profile = build_candidate_profile(parsed_resume)

        print("\n===== EXTRACTED CANDIDATE SKILLS =====")
        print(candidate_profile.get("skills", []))

        # 3. Career recommendations
        print("\n[2/4] Generating top career recommendations...")
        career_results = recommend_roles(candidate_profile, top_n=5)
        print("\n===== TOP 5 CAREER RECOMMENDATIONS =====")
        print(career_results.to_string(index=False))

        # 4. Optional Job Description matching
        report = None
        do_jd = input("\nDo you want to match against a job description? (y/n): ").strip().lower()
        if do_jd == "y":
            jd_path = input("Enter path to JD .txt file (e.g., sample_data/sample_jd.txt): ").strip()
            if os.path.isfile(jd_path):
                print("\n[3/4] Analyzing job description match & skill gap...")
                report = analyze_job_match(candidate_profile, file_path=jd_path)
                print("\n===== JOB MATCH & SKILL-GAP REPORT =====")
                print(report)
            else:
                print(f"[Warning] File not found: {jd_path}. Skipping JD match.")

        # 5. Generative AI resume & career suggestions
        print("\n[4/4] Generating AI resume improvements & learning roadmap...")
        suggestions = generate_ai_suggestions(candidate_profile)
        print("\n===== AI RESUME & CAREER SUGGESTIONS =====")
        print(suggestions)

        # 6. Interactive career chatbot
        start_chat = input("\nWould you like to open the interactive career chatbot? (y/n): ").strip().lower()
        if start_chat == "y":
            run_career_chatbot(
                candidate_profile,
                recommended_roles=career_results.to_string(index=False),
                skill_gap_report=report,
            )

    except Exception as e:
        print(f"\n[Application Error] {e}")


if __name__ == "__main__":
    main()