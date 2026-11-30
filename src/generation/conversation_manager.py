
import json
import re

from src.generation.llm_client import generate_answer


def _might_be_follow_up(query: str) -> bool:
    """
    Lightweight candidate detector.

    This does not decide whether something is a follow-up.
    It only decides whether conversation context may be useful.
    """
    text = query.strip().lower()

    if not text:
        return False

    words = text.split()

    # Short messages are often dependent on previous context.
    if len(words) <= 5:
        return True

    context_signals = (
        "that",
        "it",
        "this",
        "those",
        "these",
        "them",
        "again",
        "another example",
        "more examples",
        "explain",
        "elaborate",
        "simpler",
        "in simple terms",
        "what about",
        "how about",
        "why is that",
        "why does that",
        "how does that",
        "continue",
        "go deeper",
        "the difference",
    )

    return any(signal in text for signal in context_signals)


def _get_recent_history(
    messages: list[dict],
    max_messages: int = 6,
) -> list[dict]:
    """Keep only recent user/assistant messages."""
    return [
        {
            "role": message["role"],
            "content": message["content"],
        }
        for message in messages[-max_messages:]
        if message.get("role") in ("user", "assistant")
        and message.get("content")
    ]


def _parse_resolver_response(response: str) -> dict:
    """Parse the JSON returned by the resolver model."""
    cleaned = response.strip()

    # Handle Markdown code fences.
    cleaned = re.sub(r"^```(?:json)?\s*", "", cleaned)
    cleaned = re.sub(r"\s*```$", "", cleaned)

    result = json.loads(cleaned)

    if not isinstance(result, dict):
        raise ValueError("Resolver response must be a JSON object.")

    return result


def resolve_follow_up(
    query: str,
    messages: list[dict],
) -> dict:
    """
    Resolve a user message using recent conversation context.

    Returns:
        {
            "is_follow_up": bool,
            "resolved_query": str,
        }

    If the message is standalone, it is returned unchanged.
    """
    original_query = query.strip()

    default_result = {
        "is_follow_up": False,
        "resolved_query": original_query,
    }

    if not original_query or not messages:
        return default_result

    if not _might_be_follow_up(original_query):
        return default_result

    history = _get_recent_history(messages)

    if not history:
        return default_result

    history_text = "\n".join(
        f'{message["role"].upper()}: {message["content"]}'
        for message in history
    )

    prompt = f"""
You are a query resolver for a textbook RAG application.

Your task is to determine whether the latest user message depends
on the previous conversation.

RECENT CONVERSATION:
{history_text}

LATEST USER MESSAGE:
{original_query}

Instructions:

1. If the latest message is a standalone question, set is_follow_up to false.
2. If it refers to a previous topic, question, answer, or explanation,
   set is_follow_up to true.
3. If it is a follow-up, rewrite it as a self-contained question that
   preserves the user's actual intent.
4. Do not answer the question.
5. Do not invent facts or introduce unrelated topics.
6. If the user asks for a simpler explanation, another explanation,
   an example, or more detail, preserve the original topic and include
   that requested response style in the resolved question.
7. If the user asks about a related concept, such as "What about Type 2?",
   make the topic explicit using the conversation context.
8. If the context is insufficient to resolve the message confidently,
   set is_follow_up to false and return the original message.

Return ONLY valid JSON in this exact structure:

{{
    "is_follow_up": true,
    "resolved_query": "A self-contained question"
}}
"""

    try:
        response = generate_answer(prompt)
        result = _parse_resolver_response(response)

        is_follow_up = result.get("is_follow_up", False)
        resolved_query = result.get("resolved_query", original_query)

        if not isinstance(is_follow_up, bool):
            return default_result

        if not isinstance(resolved_query, str) or not resolved_query.strip():
            return default_result

        if not is_follow_up:
            return default_result

        return {
            "is_follow_up": True,
            "resolved_query": resolved_query.strip(),
        }

    except (ValueError, json.JSONDecodeError, TypeError, KeyError):
        # If resolution fails, don't block the user's question.
        return default_result
    except Exception:
        # Includes temporary API or model errors.
        return default_result
