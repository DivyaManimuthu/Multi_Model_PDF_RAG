import ollama
import google.generativeai as genai


def ask_ollama(context, question, model):

    prompt = f"""
You are an expert AI assistant specialized in research papers.

Document Context:
{context}

Question:
{question}

Answer:
"""

    response = ollama.chat(
        model=model,
        messages=[
            {
                "role": "user",
                "content": prompt
            }
        ]
    )

    return response["message"]["content"]


def ask_gemini(context, question):

    gemini_model = genai.GenerativeModel("gemini-2.5-flash")

    prompt = f"""
Document Context:
{context}

Question:
{question}

Answer:
"""

    response = gemini_model.generate_content(prompt)

    return response.text