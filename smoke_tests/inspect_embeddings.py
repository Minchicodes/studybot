
import numpy as np

from src.embeddings.embedding_generator import generate_embeddings


sentences = [
    "Linear regression predicts continuous numerical values.",
    "Regression models estimate numerical outcomes.",
    "A decision tree can be used for classification.",
    "The weather is sunny today.",
]


# Generate embeddings
embeddings = generate_embeddings(sentences)

print("EMBEDDING EXPERIMENT")
print("=" * 50)

print("Number of sentences:", len(sentences))
print("Embedding shape:", embeddings.shape)
print("Data type:", embeddings.dtype)


# Inspect one vector
print("\nFirst sentence:")
print(sentences[0])

print("\nFirst 10 embedding values:")
print(embeddings[0][:10])


# Calculate pairwise cosine similarities
similarity_matrix = np.dot(embeddings, embeddings.T)

print("\nCOSINE SIMILARITY MATRIX")
print("=" * 50)

for i in range(len(sentences)):
    for j in range(len(sentences)):
        print(
            f"Sentence {i + 1} vs Sentence {j + 1}: "
            f"{similarity_matrix[i, j]:.4f}"
        )
    print()

query = "What predicts continuous numerical values?"

query_embedding = generate_embeddings([query])

print("\nQUERY EMBEDDING")
print("Shape:", query_embedding.shape)

query_similarities = np.dot(
    embeddings,
    query_embedding.T,
)

print("\nQUERY VS DOCUMENT SIMILARITY")

for sentence, score in zip(sentences, query_similarities.flatten()):
    print(f"{score:.4f} | {sentence}")