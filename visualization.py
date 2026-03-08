import numpy as np
import json
import matplotlib.pyplot as plt
from sklearn.decomposition import PCA

def plot_words(words_to_plot, embeddings, word2idx):
    # Filter out out of vocabulary words
    valid_words = [w for w in words_to_plot if w in word2idx]
    indices = [word2idx[w] for w in valid_words]
    
    # Extract the vectors for the selected words
    vectors = embeddings[indices]
    
    # Use PCA to squash the 50 dimensions down to 2 dimensions
    pca = PCA(n_components=2)
    vectors_2d = pca.fit_transform(vectors)
    
    # Create the scatter plot
    plt.figure(figsize=(10, 8))
    plt.scatter(vectors_2d[:, 0], vectors_2d[:, 1], c='skyblue', edgecolors='k', s=100)
    
    # Add the word labels next to the dots
    for i, word in enumerate(valid_words):
        plt.annotate(word, xy=(vectors_2d[i, 0] + 0.01, vectors_2d[i, 1] + 0.01), fontsize=12)
        
    plt.title("Word2Vec Semantic Space (PCA Projection)", fontsize=16)
    plt.grid(True, linestyle='--', alpha=0.6)
    plt.show()

if __name__ == "__main__":
    embeddings = np.load("word2vec_embeddings.npy")
    with open("word2idx.json", "r") as f:
        word2idx = json.load(f)
        
    words_to_test = [
        'king', 'queen', 'prince', 'duke', 'tsar', # Royalty
        'france', 'italy', 'japan', 'india', # Countries
        'computer', 'hardware', 'software', 'video', # Tech
        'red', 'blue', 'green', 'yellow', 'black' # Colors
    ]
    
    plot_words(words_to_test, embeddings, word2idx)