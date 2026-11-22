import json
from google import genai
from google.genai import types

from config import GEMINI_API_KEY, GEMINI_MODEL


# Gemini client with automatic retries for temporary API errors
client = genai.Client(
    api_key=GEMINI_API_KEY,
    http_options=types.HttpOptions(
        retry_options=types.HttpRetryOptions(
            attempts=5,
            initial_delay=2.0,
            max_delay=30.0,
            http_status_codes=[408, 429, 500, 502, 503, 504]
        )
    )
)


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
        print(f"Answer generation error: {e}", flush=True)
        return f"Answer generation failed: {e}"


def summarize_pdf(pdf_chunks, summary_type):
    """
    Summarize a PDF using a Map-Reduce approach.

    MAP:
    Summarize groups of three chunks.

    REDUCE:
    Combine the partial summaries into one final summary.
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

        # MAP: Summarize groups of three chunks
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
                timeout=120
            )

            partial_summaries.append(response.output_text)

        # REDUCE: Combine partial summaries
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
            timeout=120
        )

        return final_response.output_text

    except Exception as e:

        print(f"Summarization error: {e}", flush=True)

        return f"Summarization failed: {e}"


def generate_mcqs(pdf_chunks, num_questions=5):
    """Generate MCQs using a smaller amount of PDF content."""

    if not pdf_chunks:
        raise ValueError("No PDF content available.")

    if not 1 <= num_questions <= 20:
        raise ValueError("Choose between 1 and 20 questions.")

    # Select at most 3 chunks distributed across the PDF
    max_chunks = min(len(pdf_chunks), 3)

    if len(pdf_chunks) <= 3:
        selected_chunks = pdf_chunks
    else:
        indices = [
            round(i * (len(pdf_chunks) - 1) / 2)
            for i in range(3)
        ]
        selected_chunks = [pdf_chunks[i] for i in indices]

    # Keep the context small
    context = "\n\n".join(selected_chunks)
    context = context[:1500]

    prompt = f"""
Create exactly {num_questions} educational MCQs
based ONLY on the following study material.

Rules:
1. Every question must have exactly 4 options.
2. Only one option must be correct.
3. Include a short explanation.
4. Do not invent information.
5. Return ONLY valid JSON. No markdown.

Required format:
{{
  "questions": [
    {{
      "question": "Question",
      "options": ["A", "B", "C", "D"],
      "answer": "Exact correct option",
      "explanation": "Short explanation"
    }}
  ]
}}

Study material:
{context}
"""

    response = client.interactions.create(
        model=GEMINI_MODEL,
        input=prompt,
        timeout=300
    )

    output = response.output_text.strip()

    # Remove Markdown code fences if present
    if output.startswith("```"):
        output = output.split("\n", 1)[-1]
        output = output.rsplit("```", 1)[0].strip()

    data = json.loads(output)
    questions = data.get("questions", [])

    if len(questions) != num_questions:
        raise ValueError(
            f"Expected {num_questions} questions, "
            f"but received {len(questions)}."
        )

    for question in questions:
        if (
            not isinstance(question.get("question"), str)
            or not isinstance(question.get("options"), list)
            or len(question["options"]) != 4
            or question.get("answer") not in question["options"]
            or not question.get("explanation")
        ):
            raise ValueError("Gemini returned an invalid MCQ format.")

    return questions
