import json
import re
from google import genai
from google.genai import types

from config import GEMINI_API_KEY, GEMINI_MODEL


client = genai.Client(
    api_key=GEMINI_API_KEY,
    http_options=types.HttpOptions(
        retry_options=types.HttpRetryOptions(
            attempts=5,
            initial_delay=2.0,
            max_delay=30.0,
            http_status_codes=[408, 429, 500, 502, 503, 504],
        )
    ),
)


def _generate_text(prompt, timeout=180):
    """Send a prompt to Gemini and return its text output."""
    response = client.interactions.create(
        model=GEMINI_MODEL,
        input=prompt,
        timeout=timeout,
    )
    output = getattr(response, "output_text", None)
    if not output or not output.strip():
        raise ValueError("Gemini returned an empty response.")
    return output.strip()


def generate_answer(question, retrieved_chunks):
    """Generate a document-grounded answer from retrieved PDF passages."""
    if not retrieved_chunks:
        return "I couldn't find relevant information in the uploaded document."

    context_parts = []
    for item in retrieved_chunks:
        chunk = item.get("chunk", "")
        if chunk:
            context_parts.append(chunk)
    if not context_parts:
        return "I couldn't find relevant information in the uploaded document."

    context = "\n\n--- Retrieved passage ---\n\n".join(context_parts)
    prompt = f"""
You are a careful, student-friendly study assistant.
Answer the student's question using ONLY the evidence in the supplied passages.

Rules:
1. Do not use outside knowledge or invent facts.
2. If the passages do not contain enough evidence, say clearly:
   "The uploaded document does not contain enough information to answer this question."
3. If a passage contains a source page label such as [Source: PDF page 4], cite it in the answer.
4. Do not invent page numbers or citations.
5. Explain clearly using simple language. Keep the answer focused.

RETRIEVED EVIDENCE:
{context}

STUDENT QUESTION:
{question}

ANSWER:
"""
    try:
        return _generate_text(prompt, timeout=300)
    except Exception as exc:
        print(f"Answer generation error: {exc}", flush=True)
        return f"Answer generation failed: {exc}"


def summarize_pdf(pdf_chunks, summary_type="Quick Summary"):
    """Create a document-grounded summary using map-reduce summarisation."""
    if not pdf_chunks:
        return "No PDF content available to summarize."

    if summary_type == "Quick Summary":
        section_instruction = (
            "Summarize the main ideas in this section in concise, "
            "student-friendly language. Preserve key facts and definitions."
        )
        final_instruction = (
            "Combine the section summaries into a concise summary of the "
            "document. Organize it with clear headings and remove repetition."
        )
    else:
        section_instruction = (
            "Create detailed study notes for this section. Include its "
            "definitions, concepts, steps, important points and examples "
            "when present in the text. Do not add outside information."
        )
        final_instruction = (
            "Combine these section notes into complete, well-organized "
            "revision notes. Use headings and subheadings. Preserve all "
            "important information and remove repetition. Do not add facts."
        )

    try:
        partial_summaries = []
        # Grouping three chunks keeps each request reasonably small.
        for start in range(0, len(pdf_chunks), 3):
            group_text = "\n\n".join(pdf_chunks[start:start + 3])
            partial = _generate_text(
                f"{section_instruction}\n\nUse only this document section:\n{group_text}",
                timeout=180,
            )
            partial_summaries.append(partial)

        # Reduce in batches if the PDF generated many partial summaries.
        while len(partial_summaries) > 8:
            reduced = []
            for start in range(0, len(partial_summaries), 8):
                batch = "\n\n".join(partial_summaries[start:start + 8])
                reduced.append(_generate_text(
                    "Combine these partial notes without adding information. "
                    "Keep important concepts and remove repetition:\n\n" + batch,
                    timeout=180,
                ))
            partial_summaries = reduced

        combined = "\n\n".join(partial_summaries)
        return _generate_text(
            f"{final_instruction}\n\nPARTIAL SUMMARIES:\n{combined}",
            timeout=240,
        )
    except Exception as exc:
        print(f"Summarization error: {exc}", flush=True)
        return f"Summarization failed: {exc}"


def generate_mcqs(pdf_chunks, num_questions=5):
    """Generate and validate multiple-choice questions from PDF chunks."""
    if not pdf_chunks:
        raise ValueError("No PDF content available.")
    if not 1 <= num_questions <= 20:
        raise ValueError("Choose between 1 and 20 questions.")

    # Sample chunks from across the document rather than only its beginning.
    count = min(len(pdf_chunks), 8)
    if count == len(pdf_chunks):
        selected = pdf_chunks
    else:
        indices = sorted({round(i * (len(pdf_chunks) - 1) / (count - 1)) for i in range(count)}) if count > 1 else [0]
        selected = [pdf_chunks[i] for i in indices]

    context = "\n\n".join(selected)[:10000]
    prompt = f"""
Create exactly {num_questions} educational multiple-choice questions based ONLY
on the study material below.

Requirements:
- Each question must have exactly four options.
- Exactly one option must be correct.
- The answer must exactly match one of the four option strings.
- Include a brief explanation supported by the material.
- Do not invent information.
- Return only valid JSON, without Markdown fences or extra text.

JSON format:
{{
  "questions": [
    {{
      "question": "Question text",
      "options": ["Option A", "Option B", "Option C", "Option D"],
      "answer": "Exact correct option",
      "explanation": "Short explanation"
    }}
  ]
}}

STUDY MATERIAL:
{context}
"""
    output = _generate_text(prompt, timeout=300)
    # Be tolerant of accidental Markdown fences from the model.
    output = re.sub(r"^```(?:json)?\s*|\s*```$", "", output.strip(), flags=re.IGNORECASE)
    try:
        data = json.loads(output)
    except json.JSONDecodeError as exc:
        raise ValueError(f"Gemini returned invalid JSON: {exc}") from exc

    questions = data.get("questions", []) if isinstance(data, dict) else []
    if len(questions) != num_questions:
        raise ValueError(
            f"Expected {num_questions} questions, but received {len(questions)}. "
            "Please generate the quiz again."
        )

    for index, question in enumerate(questions, start=1):
        if not isinstance(question, dict):
            raise ValueError(f"Question {index} has an invalid format.")
        options = question.get("options")
        if (
            not isinstance(question.get("question"), str)
            or not isinstance(options, list)
            or len(options) != 4
            or not all(isinstance(option, str) for option in options)
            or len(set(options)) != 4
            or question.get("answer") not in options
            or not isinstance(question.get("explanation"), str)
            or not question["explanation"].strip()
        ):
            raise ValueError(f"Question {index} has an invalid MCQ format.")

    return questions
