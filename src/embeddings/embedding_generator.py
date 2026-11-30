
import numpy as np

from src.embeddings.model import (
    EMBEDDING_DIMENSION,
    get_embedding_model,
)


def generate_embeddings(texts: list[str]) -> np.ndarray:
    """
    Convert a list of text strings into normalized embeddings.

    Returns:
        NumPy array with shape (number_of_texts, 384).
    """
    if not texts:
        return np.empty(
            (0, EMBEDDING_DIMENSION),
            dtype=np.float32,
        )

    if any(not text.strip() for text in texts):
        raise ValueError("Input texts cannot contain empty strings.")

    model = get_embedding_model()

    embeddings = model.encode(
        texts,
        convert_to_numpy=True,
        normalize_embeddings=True,
        show_progress_bar=False,
    )

    return np.asarray(embeddings, dtype=np.float32)
