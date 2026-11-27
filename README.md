# 📚 GenAI Study Assistant

An AI-powered PDF Study Assistant built using Python, Streamlit, and Google Gemini. It uses Retrieval-Augmented Generation (RAG) to help students understand study materials, get answers from PDFs, generate summaries, and create MCQ quizzes.

## ✨ Features

- **PDF Upload:** Upload study materials in PDF format.
- **Ask Your PDF:** Ask questions and receive AI-generated answers based on the uploaded document.
- **PDF Summarization:** Generate summaries of uploaded study materials.
- **MCQ Generation:** Automatically generate multiple-choice questions from PDF content.
- **RAG Pipeline:** Uses text chunking, embeddings, and semantic retrieval to find relevant information.
- **Gemini Integration:** Uses Google's Gemini models for AI-powered responses.

## 🛠️ Technologies Used

- Python
- Streamlit
- Google Gemini API
- Google Gen AI SDK
- PDF text extraction
- Embeddings and semantic retrieval
- Retrieval-Augmented Generation (RAG)

## 📁 Project Structure

```text
GenAI_Study_Assistant/
│
├── app.py
├── config.py
├── requirements.txt
├── .env.example
├── .gitignore
├── README.md
│
├── src/
│   ├── pdf_processor.py
│   ├── text_splitter.py
│   ├── embeddings.py
│   ├── retriever.py
│   └── generator.py
│
└── tests/
```

## ⚙️ Installation and Setup

### 1. Clone the repository

```bash
git clone https://github.com/charumail208-ui/genai-study-assistant.git
cd genai-study-assistant
```

### 2. Create a virtual environment

```bash
python -m venv .venv
```

Activate it:

**Windows:**
```powershell
.venv\Scripts\activate
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. Configure the Gemini API key

Create a `.env` file in the project root directory and add:

```env
GEMINI_API_KEY=your_gemini_api_key_here
```

Get your API key from [Google AI Studio](https://aistudio.google.com/).

**Important:** Never upload your actual API key or `.env` file to GitHub.

### 5. Run the application

```bash
streamlit run app.py
```

The application will open in your browser.

## 🔍 How It Works

1. Upload a PDF document.
2. Extract text from the PDF.
3. Split the extracted text into smaller chunks.
4. Generate embeddings for the text chunks.
5. Retrieve relevant chunks based on the user's question.
6. Pass the retrieved context to Gemini.
7. Generate answers, summaries, or MCQ quizzes.

## 🎯 Project Objective

The objective of this project is to make studying easier by using Generative AI and Retrieval-Augmented Generation to help students interact with their study materials more effectively.

## 👩‍💻 Author

**Charutha Rajeevan**

GitHub: [@charumail208-ui](https://github.com/charumail208-ui)

---

*Built as a Generative AI project to explore PDF-based question answering, RAG, and AI-assisted learning.*