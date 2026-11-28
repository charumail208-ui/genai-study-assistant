
import numpy as np
from google import genai
from google.genai import types

from config import GEMINI_API_KEY
from src.embeddings import EMBEDDING_MODEL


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


def retrieve_relevant_chunks(query, chunks, embeddings, top_k=3):
    """
    Retrieve the most relevant PDF chunks using cosine similarity.
    """

    print("DEBUG: Retrieval function started.", flush=True)

    # Validate input
    if not query or not query.strip():
        raise ValueError("Please enter a valid question.")

    if not chunks or not embeddings:
        print("DEBUG: No chunks or embeddings available.", flush=True)
        return []

    if len(chunks) != len(embeddings):
        raise ValueError(
            "Number of chunks and embeddings must match."
        )

    if top_k <= 0:
        return []

    print("DEBUG: Validating document embeddings...", flush=True)

    document_embeddings = np.asarray(
        embeddings,
        dtype=np.float64
    )

    if document_embeddings.ndim != 2:
        raise ValueError("Document embeddings must be a 2D array.")

    if not np.all(np.isfinite(document_embeddings)):
        raise ValueError("Document embeddings contain invalid values.")

    print("DEBUG: Document embeddings validated.", flush=True)

    # Generate embedding for the user's question
    try:
        print("DEBUG: Sending question to Gemini embedding API...", flush=True)

        result = client.models.embed_content(
            model=EMBEDDING_MODEL,
            contents=query.strip(),
            config=types.EmbedContentConfig(
                task_type="RETRIEVAL_QUERY"
            )
        )

        print("DEBUG: Gemini returned the question embedding.", flush=True)

    except Exception as e:
        print(f"DEBUG: Question embedding failed: {e}", flush=True)
        raise RuntimeError(
            f"Failed to generate question embedding: {e}"
        ) from e

    if not result.embeddings:
        raise ValueError("Gemini returned an empty question embedding.")

    query_embedding = np.asarray(
        result.embeddings[0].values,
        dtype=np.float64
    )

    if query_embedding.ndim != 1:
        raise ValueError("Question embedding has an invalid shape.")

    if not np.all(np.isfinite(query_embedding)):
        raise ValueError("Question embedding contains invalid values.")

    # Check embedding dimensions
    if document_embeddings.shape[1] != len(query_embedding):
        raise ValueError(
            "Question and document embedding dimensions do not match."
        )

    print("DEBUG: Calculating cosine similarity...", flush=True)

    # Calculate cosine similarity
    query_norm = np.linalg.norm(query_embedding)

    document_norms = np.linalg.norm(
        document_embeddings,
        axis=1
    )

    if query_norm == 0:
        raise ValueError("Question embedding has zero magnitude.")

    similarities = np.dot(
        document_embeddings,
        query_embedding
    ) / (document_norms * query_norm + 1e-10)

    # Ignore invalid scores
    similarities = np.nan_to_num(
        similarities,
        nan=-1.0,
        posinf=-1.0,
        neginf=-1.0
    )

    # Retrieve the top-k most relevant chunks
    top_indices = np.argsort(similarities)[::-1][:top_k]

    results = []

    for index in top_indices:
        results.append({
            "chunk": chunks[index],
            "score": float(similarities[index])
        })

    print(
        f"DEBUG: Retrieval completed successfully. "
        f"Retrieved {len(results)} chunks.",
        flush=True
    )

    return results
