
import numpy as np
from google import genai
from google.genai import types

from config import GEMINI_API_KEY
from src.embeddings import EMBEDDING_MODEL

client = genai.Client(api_key=GEMINI_API_KEY)


def retrieve_relevant_chunks(query, chunks, embeddings, top_k=3):
    """
    Find the most relevant PDF chunks for a user's question.
    """

    # Check whether chunks and embeddings are available
    if not chunks or not embeddings:
        return []

    # Check whether the number of chunks and embeddings match
    if len(chunks) != len(embeddings):
        raise ValueError(
            "Number of chunks and embeddings must match."
        )

    if top_k <= 0:
        return []

    # Generate an embedding for the user's question
    result = client.models.embed_content(
        model=EMBEDDING_MODEL,
        contents=query,
        config=types.EmbedContentConfig(
            task_type="RETRIEVAL_QUERY"
        )
    )

    query_embedding = np.array(
        result.embeddings[0].values
    )

    # Convert document embeddings into a NumPy array
    document_embeddings = np.array(embeddings)

    # Calculate cosine similarity
    query_norm = np.linalg.norm(query_embedding)

    document_norms = np.linalg.norm(
        document_embeddings, axis=1
    )

    if query_norm == 0:
        return []

    similarities = np.dot(
        document_embeddings, query_embedding
    ) / (document_norms * query_norm + 1e-10)

    # Get indices of the most relevant chunks
    top_indices = np.argsort(similarities)[::-1][:top_k]

    # Prepare the results
    results = []

    for index in top_indices:
        results.append({
            "chunk": chunks[index],
            "score": float(similarities[index])
        })

    return results
