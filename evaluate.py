import numpy as np

def get_similar_words(word, embeddings, word2idx, idx2word, top_n=5):
    """Finds the most similar words using Cosine Similarity."""
    if word not in word2idx:
        return f"'{word}' is not in the vocabulary."
    
    # Get the vector for the target word
    word_idx = word2idx[word]
    word_vec = embeddings[word_idx]
    
    # Calculate dot product against all other vectors
    dot_products = np.dot(embeddings, word_vec)
    
    # Calculate norms to finalize cosine similarity
    norms = np.linalg.norm(embeddings, axis=1) * np.linalg.norm(word_vec)
    similarities = dot_products / norms
    
    # Get the indices of the highest similarities (without the word itself)
    closest_indices = np.argsort(similarities)[::-1][1:top_n+1]
    
    print(f"\nMost similar words to '{word}':")
    for idx in closest_indices:
        print(f"- {idx2word[idx]}: {similarities[idx]:.4f}")