
from google import genai
from google.genai import types

from config import GEMINI_API_KEY

client = genai.Client(api_key=GEMINI_API_KEY)

EMBEDDING_MODEL = "gemini-embedding-001"


def generate_embeddings(texts):
    """
    Convert a list of text chunks into numerical embeddings.
    """

    if not texts:
        return []

    result = client.models.embed_content(
        model=EMBEDDING_MODEL,
        contents=texts,
        config=types.EmbedContentConfig(
            task_type="RETRIEVAL_DOCUMENT"
        )
    )
    if len(result.embeddings) != len(texts):
      raise ValueError("Embedding count does not match input chunks.")

    return [embedding.values for embedding in result.embeddings]
