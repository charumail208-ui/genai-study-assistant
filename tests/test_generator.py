
from google import genai

from config import GEMINI_API_KEY, GEMINI_MODEL

client = genai.Client(api_key=GEMINI_API_KEY)


def generate_answer(question, retrieved_chunks):
    """
    Generate an answer using information retrieved from the PDF.
    """

    if not retrieved_chunks:
        return "I couldn't find relevant information in the uploaded document."

    context = "\n\n".join(
        result["chunk"] for result in retrieved_chunks
    )

    prompt = f"""
You are a helpful AI study assistant.

Answer the student's question using ONLY the context
provided below.

If the answer is not available in the context,
clearly say that the uploaded document does not
contain enough information.

Explain the answer in simple, student-friendly language.

CONTEXT:
{context}

STUDENT'S QUESTION:
{question}

ANSWER:
"""

    try:
        print("Sending request to Gemini...", flush=True)

        response = client.interactions.create(
            model=GEMINI_MODEL,
            input=prompt,
            timeout=120
        )

        print("Gemini response received!", flush=True)

        return response.output_text

    except Exception as e:
        return f"Answer generation failed: {e}"


def summarize_pdf(pdf_chunks, summary_type):
    """
    Summarize a PDF using a Map-Reduce approach.
    """

    if not pdf_chunks:
        return "No PDF content available to summarize."

    if summary_type == "Quick Summary":
        instruction = """
Create a concise summary covering the main ideas.
Use simple, student-friendly language.
"""
        final_instruction = """
Combine the partial summaries into one concise,
well-organized summary of the entire document.
Remove repetition and preserve important concepts.
"""

    else:
        instruction = """
Create detailed study notes from this section.
Include headings, explanations, definitions,
important points and examples.
"""
        final_instruction = """
Combine these partial notes into complete,
organized study notes.

Use headings and subheadings.
Remove repetition but do not omit important topics.
Make the notes useful for exam preparation.
"""

    try:
        partial_summaries = []

        for i in range(0, len(pdf_chunks), 3):
            group = pdf_chunks[i:i + 3]
            group_text = "\n\n".join(group)

            print(
                f"Summarizing section {i // 3 + 1}...",
                flush=True
            )

            response = client.interactions.create(
                model=GEMINI_MODEL,
                input=f"""
{instruction}

Use only the following document content.

DOCUMENT SECTION:
{group_text}
""",
                timeout=45
            )

            partial_summaries.append(response.output_text)

        print("Combining section summaries...", flush=True)

        combined_text = "\n\n".join(partial_summaries)

        final_response = client.interactions.create(
            model=GEMINI_MODEL,
            input=f"""
{final_instruction}

Use only the information in these partial summaries.

PARTIAL SUMMARIES:
{combined_text}
""",
            timeout=45
        )

        return final_response.output_text

    except Exception as e:
        print(f"Summarization error: {e}", flush=True)
        return f"Summarization failed: {e}"
