import time
from src.ai_suggestions import get_gemini_client


def run_career_chatbot(candidate_profile, recommended_roles=None, skill_gap_report=None):
    """
    Interactive terminal-based career guidance chatbot that answers multiple
    questions using the candidate's extracted resume profile as context.
    """
    try:
        client = get_gemini_client()
    except Exception as e:
        print(f"\n[Chatbot Error] Could not initialize AI client: {e}")
        return

    skills = candidate_profile.get("skills", [])
    sections = candidate_profile.get("sections", {})

    context = (
        "You are a helpful, practical career guidance assistant.\n"
        "Use the candidate's resume details below to give personalized advice.\n"
        f"Candidate Skills: {skills}\n"
        f"Resume Sections: {sections}\n"
    )
    if recommended_roles is not None:
        context += f"Top Recommended Roles: {recommended_roles}\n"
    if skill_gap_report is not None:
        context += f"Skill-Gap Report: {skill_gap_report}\n"

    chat_history = []

    print("\n" + "=" * 50)
    print("Interactive Career Guidance Chatbot")
    print("Ask any career, skill, or interview question.")
    print("Type 'exit' or 'quit' to end the session.")
    print("=" * 50)

    while True:
        user_question = input("\nYou: ").strip()

        if not user_question:
            continue
        if user_question.lower() in {"exit", "quit", "q"}:
            print("Chatbot: Best of luck with your career journey! Goodbye.")
            break

        history_text = "\n".join(chat_history[-6:])
        full_prompt = (
            f"{context}\n"
            f"Recent Conversation:\n{history_text}\n\n"
            f"Candidate Question: {user_question}\n"
            "Provide a clear, concise, personalized answer:"
        )

        reply = None
        for attempt in range(3):
            try:
                response = client.models.generate_content(
                    model="gemini-3.8-flash",
                    contents=full_prompt,
                )
                reply = response.text
                break
            except Exception as e:
                if "503" in str(e) and attempt < 2:
                    time.sleep(2)
                    continue
                print(f"\n[Chatbot Error] {e}")
                break

        if reply:
            print(f"\nChatbot: {reply}")
            chat_history.append(f"User: {user_question}")
            chat_history.append(f"Assistant: {reply}")