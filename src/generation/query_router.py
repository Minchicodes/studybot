
import re


def handle_conversational_query(query: str) -> str | None:
    """
    Handle simple conversational queries without invoking RAG.

    Returns:
        A response string for conversational queries.
        None when the query should go through RAG.
    """

    normalized = query.lower().strip()
    normalized = re.sub(r"[^\w\s]", "", normalized)
    normalized = re.sub(r"\s+", " ", normalized)

    greetings = {
        "hi",
        "hello",
        "hey",
        "good morning",
        "good afternoon",
        "good evening",
        "hi there",
        "hello there",
    }

    help_queries = {
        "help",
        "what can you do",
        "how can you help me",
        "what is studybot",
        "how do i use studybot",
        "what can i ask you",
    }

    thanks_queries = {
        "thanks",
        "thank you",
        "thanks a lot",
        "thank you so much",
    }

    if normalized in greetings:
        return (
            "Hello! 👋 Welcome to StudyBot.\n\n"
            "I'm here to help you understand concepts "
            "from your textbooks and study materials. "
            "What would you like to learn today?"
        )

    if normalized in help_queries:
        return (
            "I'm StudyBot, your personal AI study assistant! 📚\n\n"
            "Here's what I can help you with:\n\n"
            "- Explain concepts from your textbooks.\n"
            "- Answer questions using your study materials.\n"
            "- Help you understand difficult topics.\n"
            "- Compare concepts across your learning materials.\n"
            "- Provide answers with document and page references.\n\n"
            "Try asking me something like:\n\n"
            "**Explain entropy and its significance in information theory.**"
        )

    if normalized in thanks_queries:
        return (
            "You're welcome! 😊 "
            "Feel free to ask me another study question."
        )

    return None
