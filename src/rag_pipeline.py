def build_prompt(question, docs):

    context = "\n\n".join(
        [doc.page_content for doc in docs]
    )

    prompt = f"""
You are an AI assistant.

Answer ONLY from the given context.

Context:

{context}

Question:

{question}
"""

    return prompt
