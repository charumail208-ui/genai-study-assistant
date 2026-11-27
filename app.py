import os
import tempfile
import streamlit as st

from src.pdf_processor import extract_text_from_pdf
from src.text_splitter import split_text
from src.embeddings import generate_embeddings
from src.retriever import retrieve_relevant_chunks
from src.generator import generate_answer, generate_mcqs


# PAGE CONFIGURATION
st.set_page_config(
    page_title="StudyAI | GenAI Study Assistant",
    page_icon="📚",
    layout="wide",
    initial_sidebar_state="expanded"
)


# CUSTOM WEBSITE DESIGN
st.markdown("""
<style>
.hero {
    background: linear-gradient(120deg, #172554, #2563eb);
    color: white;
    padding: 42px 38px;
    border-radius: 22px;
    margin: 12px 0 28px 0;
}
.hero-label {
    display: inline-block;
    background: rgba(255,255,255,.16);
    padding: 9px 14px;
    border-radius: 20px;
    font-size: .82rem;
    font-weight: 700;
    letter-spacing: 1px;
    margin-bottom: 18px;
}
.hero h1 {
    color: white;
    font-size: clamp(2rem, 4vw, 3.2rem);
    font-weight: 800;
    margin: 0 0 16px 0;
}
.hero p {
    color: #e5edff;
    font-size: 1.08rem;
    line-height: 1.7;
    max-width: 760px;
    margin-bottom: 0;
}
.feature-card {
    background: white;
    border: 1px solid #e2e8f0;
    border-radius: 16px;
    padding: 25px;
    min-height: 190px;
    margin-bottom: 18px;
    box-shadow: 0 5px 18px rgba(15,23,42,.05);
}
.feature-icon {
    font-size: 2rem;
    margin-bottom: 12px;
}
.feature-title {
    color: #172554;
    font-size: 1.15rem;
    font-weight: 750;
    margin-bottom: 9px;
}
.feature-description {
    color: #475569;
    font-size: .96rem;
    line-height: 1.6;
}
.footer {
    text-align: center;
    color: #64748b;
    font-size: .88rem;
    padding: 24px 8px 10px;
    margin-top: 22px;
    border-top: 1px solid #e2e8f0;
}
</style>
""", unsafe_allow_html=True)


# SESSION STATE
default_values = {
    "pdf_text": "",
    "chunks": [],
    "embeddings": [],
    "processed_file": "",
    "mcq_questions": [],
    "mcq_answers": {},
    "mcq_submitted": False
}
for key, value in default_values.items():
    if key not in st.session_state:
        st.session_state[key] = value


# SIDEBAR NAVIGATION
with st.sidebar:
    st.markdown("""
    <div style="padding:12px 0 20px 0;">
        <div style="font-size:32px;">📚</div>
        <h2 style="color:white; margin-bottom:0;">StudyAI</h2>
        <p style="color:#9CA3AF; font-size:13px;">
            Your AI learning companion
        </p>
    </div>
    """, unsafe_allow_html=True)

    st.divider()
    st.markdown("### Navigation")

    page = st.radio(
        "Choose a feature",
        ["Home", "Ask Your PDF", "Generate MCQs"],
        label_visibility="collapsed"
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


# HOME PAGE
if page == "Home":
    st.html("""
    <div class="hero">
        <div class="hero-label">✨ YOUR PERSONAL AI STUDY ASSISTANT</div>
        <h1>Study Smarter. Learn Faster.</h1>
        <p>
            Turn your study materials into an interactive
            learning experience with Artificial Intelligence.
            Upload your notes, ask questions and test your knowledge.
        </p>
    </div>
    """)

    st.subheader("What can StudyAI do for you?")
    col1, col2 = st.columns(2)

    with col1:
        st.html("""
        <div class="feature-card">
            <div class="feature-icon">📄</div>
            <div class="feature-title">Upload Study Materials</div>
            <div class="feature-description">
                Upload your PDF notes and let the application
                extract and process the content automatically.
            </div>
        </div>
        """)

    with col2:
        st.html("""
        <div class="feature-card">
            <div class="feature-icon">💬</div>
            <div class="feature-title">Ask Your PDF</div>
            <div class="feature-description">
                Ask questions about your study materials and
                receive AI-generated answers based on relevant
                information from your document.
            </div>
        </div>
        """)

    col3, col4 = st.columns(2)
    with col3:
        st.html("""
        <div class="feature-card">
            <div class="feature-icon">🧠</div>
            <div class="feature-title">Generate MCQs</div>
            <div class="feature-description">
                Create multiple-choice practice questions
                automatically from your uploaded study material.
            </div>
        </div>
        """)

    with col4:
        st.html("""
        <div class="feature-card">
            <div class="feature-icon">🏆</div>
            <div class="feature-title">Track Your Performance</div>
            <div class="feature-description">
                Submit your quiz, check correct answers,
                understand explanations and calculate your score.
            </div>
        </div>
        """)

    st.divider()
    st.subheader("🚀 How to get started")
    st.markdown("""
    1. Open **Ask Your PDF** from the sidebar.
    2. Upload your study material in PDF format.
    3. Click **Process PDF** and wait for processing.
    4. Ask questions or navigate to **Generate MCQs**.
    5. Practice and evaluate your understanding!
    """)

    if st.session_state["processed_file"]:
        st.success(
            f"Your current study material is ready: "
            f"{st.session_state['processed_file']}"
        )
    else:
        st.info("Start by uploading a PDF in the Ask Your PDF section.")

    st.html("""
    <div class="footer">
        StudyAI | GenAI Study Assistant<br>
        Built with Python, Streamlit and Google Gemini
    </div>
    """)


# ASK YOUR PDF
elif page == "Ask Your PDF":
    st.title("💬 Ask Your PDF")
    st.markdown("Upload your study material and interact with it using AI.")
    st.divider()
    st.subheader("📄 Upload your study material")

    uploaded_file = st.file_uploader(
        "Choose a PDF file",
        type=["pdf"],
        key="pdf_uploader"
    )

    if uploaded_file is not None:
        st.success(f"Selected file: {uploaded_file.name}")

        if st.button("⚙️ Process PDF", use_container_width=True):
            with st.spinner("Extracting text and generating embeddings..."):
                temp_path = None
                try:
                    with tempfile.NamedTemporaryFile(
                        delete=False, suffix=".pdf"
                    ) as temp_file:
                        temp_file.write(uploaded_file.getvalue())
                        temp_path = temp_file.name

                    text = extract_text_from_pdf(temp_path)
                    chunks = split_text(text)

                    if not chunks:
                        st.error("No text chunks could be generated.")
                    else:
                        embeddings = generate_embeddings(chunks)

                        st.session_state["pdf_text"] = text
                        st.session_state["chunks"] = chunks
                        st.session_state["embeddings"] = embeddings
                        st.session_state["processed_file"] = uploaded_file.name

                        st.session_state["mcq_questions"] = []
                        st.session_state["mcq_answers"] = {}
                        st.session_state["mcq_submitted"] = False

                        st.success("Your PDF has been processed successfully!")
                        st.balloons()
                        st.subheader("📊 Processing Summary")

                        col1, col2, col3 = st.columns(3)
                        col1.metric("Extracted Characters", f"{len(text):,}")
                        col2.metric("Total Chunks", len(chunks))
                        col3.metric("Total Embeddings", len(embeddings))

                        with st.expander("Preview extracted PDF text"):
                            st.text_area(
                                "Extracted content",
                                text[:2000],
                                height=220,
                                disabled=True
                            )

                except Exception as e:
                    st.error(f"PDF processing failed: {e}")
                finally:
                    if temp_path and os.path.exists(temp_path):
                        os.remove(temp_path)

    # QUESTION ANSWERING
    if st.session_state["chunks"]:
        st.divider()
        st.subheader("🤖 Ask a question about your PDF")
        st.caption(
            "Ask anything related to the content of your uploaded document."
        )

        question = st.text_input(
            "Enter your question:",
            placeholder="Example: What is Machine Learning?"
        )

        if st.button("🔍 Get Answer", use_container_width=True):
            if not question.strip():
                st.warning("Please enter a question first.")
            else:
                with st.spinner(
                    "Finding relevant information and generating your answer..."
                ):
                    try:
                        retrieved_chunks = retrieve_relevant_chunks(
                            question,
                            st.session_state["chunks"],
                            st.session_state["embeddings"],
                            top_k=3
                        )
                        answer = generate_answer(question, retrieved_chunks)

                        st.divider()
                        st.subheader("✨ AI Generated Answer")
                        st.markdown(answer)

                        with st.expander("📚 View retrieved PDF context"):
                            for i, result in enumerate(retrieved_chunks, start=1):
                                st.markdown(
                                    f"**Result {i} | "
                                    f"Similarity: {result['score']:.4f}**"
                                )
                                st.write(result["chunk"])
                                st.divider()

                    except Exception as e:
                        st.error(f"Question answering failed: {e}")


# GENERATE MCQS
elif page == "Generate MCQs":
    st.title("🧠 AI Quiz Generator")
    st.markdown(
        "Test your understanding with automatically generated "
        "multiple-choice questions from your study material."
    )
    st.divider()

    if not st.session_state["chunks"]:
        st.warning(
            "Please upload and process a PDF first in the Ask Your PDF section."
        )
        st.info(
            "Once your PDF is processed, you can generate a practice quiz here."
        )
    else:
        st.success(
            f"📄 Study material ready: "
            f"{st.session_state['processed_file']}"
        )
        st.subheader("⚙️ Configure your quiz")

        num_questions = st.slider(
            "How many questions would you like?",
            min_value=1,
            max_value=20,
            value=5
        )

        if st.button("✨ Generate Quiz", use_container_width=True):
            with st.spinner("Gemini is preparing your practice questions..."):
                try:
                    questions = generate_mcqs(
                        st.session_state["chunks"],
                        num_questions
                    )
                    st.session_state["mcq_questions"] = questions
                    st.session_state["mcq_submitted"] = False
                    st.session_state["mcq_answers"] = {}
                    st.success("Your quiz is ready! Good luck!")
                except Exception as e:
                    st.error(f"MCQ generation failed: {e}")

        # DISPLAY QUIZ
        if st.session_state["mcq_questions"]:
            st.divider()
            st.subheader("📝 Your Practice Quiz")
            st.caption(
                f"Total questions: {len(st.session_state['mcq_questions'])}"
            )

            with st.form("mcq_quiz_form"):
                selected_answers = {}

                for i, question in enumerate(st.session_state["mcq_questions"]):
                    st.markdown(f"### Question {i + 1}")
                    st.markdown(f"**{question['question']}**")

                    selected_answers[i] = st.radio(
                        "Choose your answer:",
                        question["options"],
                        index=None,
                        key=f"mcq_{i}"
                    )
                    st.divider()

                submitted = st.form_submit_button(
                    "🏆 Submit Quiz",
                    use_container_width=True
                )

                if submitted:
                    if any(answer is None for answer in selected_answers.values()):
                        st.warning(
                            "Please answer all questions before submitting."
                        )
                    else:
                        st.session_state["mcq_answers"] = selected_answers
                        st.session_state["mcq_submitted"] = True
                        st.rerun()

            # QUIZ RESULTS
            if st.session_state["mcq_submitted"]:
                questions = st.session_state["mcq_questions"]
                answers = st.session_state["mcq_answers"]
                score = 0

                st.divider()
                st.subheader("🏆 Your Quiz Results")

                for i, question in enumerate(questions):
                    user_answer = answers.get(i)

                    if user_answer == question["answer"]:
                        score += 1
                        st.success(f"Question {i + 1}: Correct! 🎉")
                    else:
                        st.error(f"Question {i + 1}: Incorrect")

                    st.markdown(f"**Your answer:** {user_answer}")
                    st.markdown(f"**Correct answer:** {question['answer']}")
                    st.markdown(f"**Explanation:** {question['explanation']}")
                    st.divider()

                percentage = (score / len(questions)) * 100
                st.subheader(f"Your Score: {score}/{len(questions)}")
                st.progress(int(percentage))

                col1, col2 = st.columns(2)
                col1.metric("Percentage", f"{percentage:.1f}%")
                col2.metric("Correct Answers", f"{score}/{len(questions)}")

                if percentage == 100:
                    st.success("Excellent! Perfect score! 🎉")
                    st.balloons()
                elif percentage >= 60:
                    st.success("Good job! Keep practising! 👏")
                else:
                    st.info(
                        "Keep learning. You can improve with more practice!"
                    )

                if st.button(
                    "🔄 Generate Another Quiz",
                    use_container_width=True
                ):
                    st.session_state["mcq_questions"] = []
                    st.session_state["mcq_answers"] = {}
                    st.session_state["mcq_submitted"] = False
                    st.rerun()
