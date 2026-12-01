from src.resume_parser import parse_resume
from src.skill_extraction import build_candidate_profile
from src.career_recommendation import recommend_roles
from src.job_matching import analyze_job_match, print_report


# 1. Parse resume PDF
resume_path = "sample_data/text_resume.pdf"

parsed_resume = parse_resume(resume_path)

print("\n===== RESUME PARSED =====")
print(parsed_resume["sections"])


# 2. Build candidate profile
candidate_profile = build_candidate_profile(parsed_resume)

print("\n===== CANDIDATE PROFILE =====")
print(candidate_profile["skills"])


# 3. Generate career recommendations
career_results = recommend_roles(
    candidate_profile,
    top_n=5
)

print("\n===== CAREER RECOMMENDATIONS =====")
print(career_results.to_string(index=False))


# 4. Analyze against a job description
report = analyze_job_match(
    candidate_profile,
    file_path="sample_data/sample_jd.txt"
)

print_report(report)