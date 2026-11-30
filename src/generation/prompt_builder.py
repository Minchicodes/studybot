
def build_prompt(query: str, context: str) -> str:
    """
    Build a RAG prompt using the user question and retrieved context.
    """
    if not query.strip():
        raise ValueError("Query cannot be empty.")

    if not context.strip():
        raise ValueError("Context cannot be empty.")

    prompt = f"""
You are a helpful study assistant.

Answer the user's question using only the information
provided in the context below.

Instructions:
1. Provide a clear and accurate explanation.
2. Do not introduce facts that are not supported by the context.
3. If the context does not contain enough information,
   explicitly say that you do not have enough information.
4. Explain technical concepts in simple language.
5. Include source page references when appropriate.

Context:
{context}

Question:
{query}

Answer:
"""
    return prompt.strip()
