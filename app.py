import csv
import io
import os
import re
import tempfile
import streamlit as st

from src.pdf_processor import extract_text_from_pdf
from src.text_splitter import split_text
from src.embeddings import generate_embeddings
from src.retriever import retrieve_relevant_chunks
from src.generator import generate_answer, generate_mcqs, summarize_pdf


st.set_page_config(
    page_title="StudyAI | GenAI Study Assistant",
    page_icon="📚",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
    .hero {background:linear-gradient(120deg,#172554,#2563eb);color:white;padding:42px 38px;border-radius:22px;margin:12px 0 28px 0;}
    .hero-label {display:inline-block;background:rgba(255,255,255,.16);padding:9px 14px;border-radius:20px;font-size:.82rem;font-weight:700;letter-spacing:1px;margin-bottom:18px;}
    .hero h1 {color:white;font-size:clamp(2rem,4vw,3.2rem);font-weight:800;margin:0 0 16px 0;}
    .hero p {color:#e5edff;font-size:1.08rem;line-height:1.7;max-width:760px;margin-bottom:0;}
    .feature-card {background:white;border:1px solid #e2e8f0;border-radius:16px;padding:25px;min-height:170px;margin-bottom:18px;box-shadow:0 5px 18px rgba(15,23,42,.05);}
    .feature-icon {font-size:2rem;margin-bottom:12px;}
    .feature-title {color:#172554;font-size:1.15rem;font-weight:750;margin-bottom:9px;}
    .feature-description {color:#475569;font-size:.96rem;line-height:1.6;}
    .footer {text-align:center;color:#64748b;font-size:.88rem;padding:24px 8px 10px;margin-top:22px;border-top:1px solid #e2e8f0;}
    </style>
    """,
    unsafe_allow_html=True,
)


DEFAULTS = {
    "pdf_text": "",
    "chunks": [],
    "embeddings": [],
    "processed_file": "",
    "mcq_questions": [],
    "mcq_answers": {},
    "mcq_submitted": False,
    "last_answer": "",
}

for key, value in DEFAULTS.items():
    if key not in st.session_state:
        st.session_state[key] = value


def page_for_chunk(chunk_index):
    """Find the PDF page containing the start of a chunk."""
    if chunk_index < 0:
        return None

    text = st.session_state["pdf_text"]
    chunk_size = 500
    overlap = 100
    chunk_start = chunk_index * (chunk_size - overlap)
    markers = list(
        re.finditer(r"---\s*Page\s+(\d+)\s*---", text, flags=re.IGNORECASE)
    )

    current_page = None
    for marker in markers:
        if marker.start() <= chunk_start:
            current_page = marker.group(1)
        else:
            break
    return current_page


def make_evaluation_csv():
    """Create a blank 15-question evaluation recording sheet."""
    output = io.StringIO()
    writer = csv.writer(output)
    writer.writerow(
        [
            "Test_ID",
            "Question",
            "Expected_Answer_or_Evidence",
            "Answerable_From_PDF (Yes/No)",
            "Actual_System_Response",
            "Result (Pass/Fail)",
            "Notes",
        ]
    )
    for i in range(1, 16):
        writer.writerow([i, "", "", "", "", "", ""])
    return output.getvalue().encode("utf-8")


# ----------------------------- SIDEBAR ---------------------------------
with st.sidebar:
    st.markdown(
        """
        <div style="padding:12px 0 20px 0;">
          <div style="font-size:32px;">📚</div>
          <h2 style="color:white;margin-bottom:0;">StudyAI</h2>
          <p style="color:#9CA3AF;font-size:13px;">Your AI learning companion</p>
        </div>
        """,
        unsafe_allow_html=True,
    )
    st.divider()

    page = st.radio(
        "Choose a feature",
        ["Home", "Ask Your PDF", "Summarize PDF", "Generate MCQs", "Evaluation"],
        label_visibility="collapsed",
    )

    st.divider()
    st.markdown("### 📖 Current Study Material")
    if st.session_state["processed_file"]:
        st.success("PDF processed")
        st.caption(st.session_state["processed_file"])
        st.caption(f"{len(st.session_state['chunks'])} text chunks")
    else:
        st.info("No PDF processed yet.")

    st.divider()
    st.caption("Powered by Google Gemini")


# ------------------------------- HOME ----------------------------------
if page == "Home":
    st.html(
        """
        <div class="hero">
          <div class="hero-label">✨ YOUR PERSONAL AI STUDY ASSISTANT</div>
          <h1>Study Smarter. Learn Faster.</h1>
          <p>Turn your study materials into an interactive learning experience with Artificial Intelligence. Upload your notes, ask questions, revise concepts and test your knowledge.</p>
        </div>
        """
    )

    st.subheader("What can StudyAI do for you?")
    features = [
        ("📄", "Upload Study Materials", "Upload PDF notes and automatically extract and process their content."),
        ("💬", "Ask Your PDF", "Ask questions and receive answers grounded in retrieved document passages."),
        ("📝", "Revision Summaries", "Generate concise summaries or detailed study notes from your PDF."),
        ("🧠", "Generate MCQs", "Create practice questions, submit your answers and review your score."),
    ]

    cols = st.columns(2)
    for i, (icon, title, description) in enumerate(features):
        with cols[i % 2]:
            st.html(
                f"<div class='feature-card'><div class='feature-icon'>{icon}</div>"
                f"<div class='feature-title'>{title}</div>"
                f"<div class='feature-description'>{description}</div></div>"
            )

    st.divider()
    st.subheader("🚀 How to get started")
    st.markdown(
        "1. Open **Ask Your PDF** from the sidebar.\n"
        "2. Upload a text-based PDF.\n"
        "3. Click **Process PDF** and wait for embeddings to be created.\n"
        "4. Ask questions, create revision notes or generate a quiz."
    )

    if st.session_state["processed_file"]:
        st.success(f"Your study material is ready: {st.session_state['processed_file']}")
    else:
        st.info("Start by uploading a PDF in the Ask Your PDF section.")

    st.markdown(
        '<div class="footer">StudyAI | GenAI Study Assistant<br>'
        "Built with Python, Streamlit and Google Gemini</div>",
        unsafe_allow_html=True,
    )


# ---------------------------- ASK YOUR PDF -----------------------------
elif page == "Ask Your PDF":
    st.title("💬 Ask Your PDF")
    st.write("Upload study material, then ask questions about its contents.")

    uploaded_file = st.file_uploader("Choose a PDF file", type=["pdf"], key="pdf_uploader")

    if uploaded_file is not None:
        st.success(f"Selected file: {uploaded_file.name}")

        if st.button("⚙️ Process PDF", use_container_width=True):
            temp_path = None
            try:
                with st.spinner("Extracting text and generating embeddings..."):
                    with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as temp_file:
                        temp_file.write(uploaded_file.getvalue())
                        temp_path = temp_file.name

                    text = extract_text_from_pdf(temp_path)
                    chunks = split_text(text)

                    if not chunks:
                        raise ValueError("No text chunks could be generated from this PDF.")

                    embeddings = generate_embeddings(chunks)
                    if len(embeddings) != len(chunks):
                        raise ValueError("Embedding count does not match the number of chunks.")

                    st.session_state["pdf_text"] = text
                    st.session_state["chunks"] = chunks
                    st.session_state["embeddings"] = embeddings
                    st.session_state["processed_file"] = uploaded_file.name
                    st.session_state["mcq_questions"] = []
                    st.session_state["mcq_answers"] = {}
                    st.session_state["mcq_submitted"] = False

                st.success("Your PDF has been processed successfully!")
                col1, col2, col3 = st.columns(3)
                col1.metric("Extracted Characters", f"{len(text):,}")
                col2.metric("Total Chunks", len(chunks))
                col3.metric("Total Embeddings", len(embeddings))

                with st.expander("Preview extracted PDF text"):
                    st.text_area("Extracted content", text[:2500], height=220, disabled=True)

            except Exception as exc:
                st.error(f"PDF processing failed: {exc}")
            finally:
                if temp_path and os.path.exists(temp_path):
                    os.remove(temp_path)

    if st.session_state["chunks"]:
        st.divider()
        st.subheader("🤖 Ask a question about your PDF")

        question = st.text_input(
            "Enter your question:",
            placeholder="Example: What is Machine Learning?",
        )
        threshold = st.slider(
            "Minimum retrieval similarity for answering",
            min_value=0.0,
            max_value=1.0,
            value=0.45,
            step=0.05,
            help="This is a heuristic filter, not a calibrated confidence score. Adjust it after testing your own PDF.",
        )

        if st.button("🔍 Get Answer", use_container_width=True):
            if not question.strip():
                st.warning("Please enter a question first.")
            else:
                retrieved = []
                try:
                    with st.spinner("Finding relevant evidence and generating your answer..."):
                        # Diagnostic messages appear in the PowerShell terminal.
                        print("DEBUG 1: Starting PDF retrieval...", flush=True)

                        retrieved = retrieve_relevant_chunks(
                            question,
                            st.session_state["chunks"],
                            st.session_state["embeddings"],
                            top_k=3,
                        )

                        print("DEBUG 2: PDF retrieval completed!", flush=True)

                        if not retrieved:
                            answer = (
                                "The uploaded document does not contain enough information "
                                "to answer this question."
                            )
                        else:
                            best_score = max(item["score"] for item in retrieved)

                            if best_score < threshold:
                                answer = (
                                    "The uploaded document does not contain sufficiently relevant "
                                    "evidence to answer this question. Try rephrasing the question "
                                    "or checking the PDF."
                                )
                            else:
                                cited_results = []
                                for item in retrieved:
                                    copied = dict(item)
                                    try:
                                        chunk_index = st.session_state["chunks"].index(item["chunk"])
                                    except ValueError:
                                        chunk_index = -1

                                    page_number = page_for_chunk(chunk_index)
                                    if page_number:
                                        copied["chunk"] = (
                                            f"[Source: uploaded PDF, page {page_number}]\n"
                                            f"{item['chunk']}"
                                        )
                                    cited_results.append(copied)

                                print("DEBUG 3: Starting Gemini answer generation...", flush=True)
                                answer = generate_answer(question, cited_results)
                                print("DEBUG 4: Gemini answer generation completed!", flush=True)

                        st.session_state["last_answer"] = answer

                    st.subheader("✨ AI Generated Answer")
                    st.markdown(answer)

                    if retrieved:
                        st.caption(
                            "Similarity scores indicate retrieval relevance; "
                            "they are not probabilities of correctness."
                        )
                        with st.expander("📚 View retrieved PDF evidence"):
                            for number, item in enumerate(retrieved, start=1):
                                try:
                                    chunk_index = st.session_state["chunks"].index(item["chunk"])
                                except ValueError:
                                    chunk_index = -1

                                page_number = page_for_chunk(chunk_index)
                                source = (
                                    f"PDF page {page_number}"
                                    if page_number
                                    else "PDF page reference unavailable"
                                )
                                st.markdown(
                                    f"**Passage {number} | {source} | "
                                    f"Similarity: {item['score']:.4f}**"
                                )
                                st.write(item["chunk"])
                                st.divider()

                except Exception as exc:
                    print(f"QUESTION ANSWERING ERROR: {exc}", flush=True)
                    st.error(f"Question answering failed: {exc}")


# --------------------------- SUMMARIZE PDF ------------------------------
elif page == "Summarize PDF":
    st.title("📝 Summarize Your PDF")
    st.write("Create revision material using only the content extracted from your uploaded PDF.")

    if not st.session_state["chunks"]:
        st.warning("Please upload and process a PDF first in Ask Your PDF.")
    else:
        summary_type = st.radio(
            "Choose summary type",
            ["Quick Summary", "Detailed Study Notes"],
            horizontal=True,
        )

        if st.button("✨ Generate Summary", use_container_width=True):
            with st.spinner(
                "Generating your document-based revision material. Large PDFs may take some time..."
            ):
                result = summarize_pdf(st.session_state["chunks"], summary_type)

            if result.startswith("Summarization failed:"):
                st.error(result)
            else:
                st.markdown("### 📖 Your Revision Material")
                st.markdown(result)
                st.download_button(
                    "⬇️ Download notes as Markdown",
                    data=result.encode("utf-8"),
                    file_name="studyai_revision_notes.md",
                    mime="text/markdown",
                    use_container_width=True,
                )


# ---------------------------- GENERATE MCQS ----------------------------
elif page == "Generate MCQs":
    st.title("🧠 AI Quiz Generator")
    st.write("Generate multiple-choice questions from your uploaded study material.")

    if not st.session_state["chunks"]:
        st.warning("Please upload and process a PDF first in Ask Your PDF.")
    else:
        st.success(f"📄 Study material ready: {st.session_state['processed_file']}")
        num_questions = st.slider("How many questions would you like?", 1, 20, 5)

        if st.button("✨ Generate Quiz", use_container_width=True):
            try:
                with st.spinner("Gemini is preparing your practice questions..."):
                    questions = generate_mcqs(st.session_state["chunks"], num_questions)

                st.session_state["mcq_questions"] = questions
                st.session_state["mcq_submitted"] = False
                st.session_state["mcq_answers"] = {}
                st.success("Your quiz is ready!")
            except Exception as exc:
                st.error(f"MCQ generation failed: {exc}")

        if st.session_state["mcq_questions"]:
            questions = st.session_state["mcq_questions"]
            st.divider()
            st.subheader("📝 Your Practice Quiz")

            with st.form("mcq_quiz_form"):
                selected = {}
                for i, item in enumerate(questions):
                    st.markdown(f"### Question {i + 1}")
                    st.markdown(f"**{item['question']}**")
                    selected[i] = st.radio(
                        "Choose your answer:",
                        item["options"],
                        index=None,
                        key=f"mcq_answer_{i}",
                    )
                    st.divider()

                submitted = st.form_submit_button("🏆 Submit Quiz", use_container_width=True)
                if submitted:
                    if any(value is None for value in selected.values()):
                        st.warning("Please answer all questions before submitting.")
                    else:
                        st.session_state["mcq_answers"] = selected
                        st.session_state["mcq_submitted"] = True
                        st.rerun()

            if st.session_state["mcq_submitted"]:
                answers = st.session_state["mcq_answers"]
                score = 0
                st.subheader("🏆 Your Quiz Results")

                for i, item in enumerate(questions):
                    user_answer = answers.get(i)
                    if user_answer == item["answer"]:
                        score += 1
                        st.success(f"Question {i + 1}: Correct!")
                    else:
                        st.error(f"Question {i + 1}: Incorrect")

                    st.markdown(f"**Your answer:** {user_answer}")
                    st.markdown(f"**Correct answer:** {item['answer']}")
                    st.markdown(f"**Explanation:** {item['explanation']}")
                    st.divider()

                percentage = score / len(questions) * 100
                st.subheader(f"Your Score: {score}/{len(questions)}")
                st.progress(int(percentage))
                col1, col2 = st.columns(2)
                col1.metric("Percentage", f"{percentage:.1f}%")
                col2.metric("Correct Answers", f"{score}/{len(questions)}")

                if percentage == 100:
                    st.success("Excellent! Perfect score!")
                    st.balloons()
                elif percentage >= 60:
                    st.success("Good job! Keep practising!")
                else:
                    st.info("Keep learning. You can improve with more practice!")

                if st.button("🔄 Generate Another Quiz", use_container_width=True):
                    st.session_state["mcq_questions"] = []
                    st.session_state["mcq_answers"] = {}
                    st.session_state["mcq_submitted"] = False
                    st.rerun()


# ------------------------------ EVALUATION ------------------------------
elif page == "Evaluation":
    st.title("🧪 RAG Evaluation")
    st.write(
        "Test your StudyAI application using 15 questions. "
        "Check whether it answers correctly from the PDF and whether "
        "it abstains when the answer is not available."
    )

    # Create 15 evaluation records
    if "evaluation_records" not in st.session_state:
        st.session_state["evaluation_records"] = [
            {
                "question": "",
                "expected": "",
                "answerable": "Yes",
                "actual": "",
                "similarity": "",
                "tested": False,
                "result": "Not reviewed",
            }
            for _ in range(15)
        ]

    records = st.session_state["evaluation_records"]

    if not st.session_state["chunks"] or not st.session_state["embeddings"]:
        st.warning("Please upload and process a PDF in the Ask Your PDF page before starting evaluation.")
    else:
        st.success("PDF loaded. You can now run your evaluation tests.")

        st.info(
            "Enter a question and the expected answer or evidence. "
            "Choose 'No' for questions whose answers are not present in the PDF. "
            "Run each test individually."
        )

        for i in range(15):
            record = records[i]

            with st.expander(f"Test {i + 1}", expanded=(i == 0)):
                with st.form(key=f"evaluation_form_{i}"):

                    question = st.text_input(
                        "Test question",
                        value=record["question"],
                        key=f"eval_question_{i}",
                        placeholder="Enter a question based on your PDF..."
                    )

                    expected = st.text_area(
                        "Expected answer or evidence",
                        value=record["expected"],
                        key=f"eval_expected_{i}",
                        placeholder="What should the system answer? For unanswerable questions, mention that the answer should not be in the PDF."
                    )

                    answerable = st.selectbox(
                        "Is the answer available in the PDF?",
                        ["Yes", "No"],
                        index=0 if record["answerable"] == "Yes" else 1,
                        key=f"eval_answerable_{i}"
                    )

                    run_test = st.form_submit_button(
                        f"▶ Run Test {i + 1}",
                        use_container_width=True
                    )

                if run_test:
                    if not question.strip():
                        st.error("Please enter a test question.")
                    elif not expected.strip():
                        st.error("Please enter the expected answer or evidence.")
                    else:
                        try:
                            with st.spinner("Running your question through the RAG system..."):
                                retrieved = retrieve_relevant_chunks(
                                    question,
                                    st.session_state["chunks"],
                                    st.session_state["embeddings"],
                                    top_k=3,
                                )

                                threshold = 0.45

                                if not retrieved:
                                    answer = (
                                        "The uploaded document does not contain enough "
                                        "information to answer this question."
                                    )
                                    best_score = 0.0

                                else:
                                    best_score = max(
                                        item["score"] for item in retrieved
                                    )

                                    if best_score < threshold:
                                        answer = (
                                            "The uploaded document does not contain "
                                            "sufficiently relevant evidence to answer "
                                            "this question."
                                        )
                                    else:
                                        cited_results = []

                                        for item in retrieved:
                                            copied = dict(item)
                                            chunk_index = st.session_state[
                                                "chunks"
                                            ].index(item["chunk"])

                                            page_number = page_for_chunk(chunk_index)

                                            if page_number:
                                                copied["chunk"] = (
                                                    f"[Source: uploaded PDF, "
                                                    f"page {page_number}]\n"
                                                    f"{item['chunk']}"
                                                )

                                            cited_results.append(copied)

                                        answer = generate_answer(
                                            question,
                                            cited_results
                                        )

                            record["question"] = question
                            record["expected"] = expected
                            record["answerable"] = answerable
                            record["actual"] = answer
                            record["similarity"] = round(
                                float(best_score), 4
                            )
                            record["tested"] = True
                            record["result"] = "Not reviewed"

                            st.success("Test completed. Review the actual response below.")

                        except Exception as e:
                            st.error(f"Test could not be completed: {e}")

                # Display the saved result
                if record["tested"]:
                    st.markdown("**Actual system response:**")
                    st.write(record["actual"])

                    st.caption(
                        f"Best similarity score: {record['similarity']}"
                    )

                    result_options = [
                        "Not reviewed",
                        "Pass",
                        "Fail"
                    ]

                    current_result = st.selectbox(
                        "Evaluate this response",
                        result_options,
                        index=result_options.index(record["result"]),
                        key=f"eval_result_{i}",
                        help=(
                            "Pass if the answer matches the PDF evidence, "
                            "or if the system correctly abstains when the "
                            "answer is absent. Otherwise select Fail."
                        )
                    )

                    record["result"] = current_result

        # Evaluation summary
        st.divider()
        st.subheader("📊 Evaluation Summary")

        tested_records = [
            r for r in records if r["tested"]
        ]

        reviewed_records = [
            r for r in tested_records
            if r["result"] in ["Pass", "Fail"]
        ]

        passed = sum(
            1 for r in reviewed_records if r["result"] == "Pass"
        )

        failed = sum(
            1 for r in reviewed_records if r["result"] == "Fail"
        )

        col1, col2, col3, col4 = st.columns(4)

        col1.metric("Tests Run", len(tested_records))
        col2.metric("Passed", passed)
        col3.metric("Failed", failed)

        if reviewed_records:
            accuracy = (passed / len(reviewed_records)) * 100
            col4.metric("Pass Rate", f"{accuracy:.1f}%")
        else:
            col4.metric("Pass Rate", "Not available")

        st.caption(
            f"{len(reviewed_records)} of {len(tested_records)} completed "
            "tests have been reviewed."
        )

        # Download completed evaluation
        output = io.StringIO()
        writer = csv.writer(output)

        writer.writerow([
            "Test_ID",
            "Question",
            "Expected_Answer_or_Evidence",
            "Answerable_From_PDF",
            "Actual_System_Response",
            "Best_Similarity",
            "Result",
        ])

        for i, record in enumerate(records):
            writer.writerow([
                i + 1,
                record["question"],
                record["expected"],
                record["answerable"],
                record["actual"],
                record["similarity"],
                record["result"],
            ])

        st.download_button(
            "⬇️ Download Evaluation Results CSV",
            data=output.getvalue(),
            file_name="studyai_evaluation_results.csv",
            mime="text/csv",
            use_container_width=True,
        )

        st.warning(
            "Important: Review every generated response against your PDF "
            "before marking it Pass or Fail. The pass rate is based on your "
            "manual evaluation, not an automatic correctness check."
        )