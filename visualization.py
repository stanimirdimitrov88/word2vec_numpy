import numpy as np
import json
import matplotlib.pyplot as plt
from sklearn.decomposition import PCA

def plot_colored_clusters(embeddings, word2idx):
    # Define categories and their colors
    categories = {
        'Royalty (Gold)': (['king', 'queen', 'prince', 'duke', 'tsar'], '#FFD700'),
        'Geography (Green)': (['france', 'italy', 'japan', 'india'], '#32CD32'),
        'Technology (Blue)': (['computer', 'hardware', 'software', 'video'], '#1E90FF'),
        'Colors (Red)': (['red', 'blue', 'green', 'yellow', 'black'], '#FF6347')
    }
    
    all_valid_words = []
    all_indices = []
    
    for label, (words, color) in categories.items():
        for w in words:
            if w in word2idx:
                all_valid_words.append(w)
                all_indices.append(word2idx[w])
                
    # Run PCA on the combined group
    vectors = embeddings[all_indices]
    pca = PCA(n_components=2)
    vectors_2d = pca.fit_transform(vectors)
    
    plt.figure(figsize=(12, 9))
    
    for label, (words, color) in categories.items():
        # Find the coordinates only for the words in this specific category
        cat_x, cat_y, cat_words = [], [], []
        for i, w in enumerate(all_valid_words):
            if w in words:
                cat_x.append(vectors_2d[i, 0])
                cat_y.append(vectors_2d[i, 1])
                cat_words.append(w)
                
        if cat_x:
            plt.scatter(cat_x, cat_y, c=color, edgecolors='k', s=150, label=label.split(' ')[0])
            for j, w in enumerate(cat_words):
                plt.annotate(w, xy=(cat_x[j] + 0.02, cat_y[j] + 0.02), fontsize=12)

    plt.title("Word2Vec Semantic Clusters (PCA Projection)", fontsize=16)
    plt.legend(loc='best')
    plt.grid(True, linestyle='--', alpha=0.5)
    plt.tight_layout()
    
    print("Saving plot as 'pca_plot.png'...")
    plt.savefig('pca_plot.png', dpi=300)
    plt.show()

if __name__ == "__main__":
    embeddings = np.load("word2vec_embeddings.npy")
    with open("word2idx.json", "r") as f:
        word2idx = json.load(f)
        
    plot_colored_clusters(embeddings, word2idx)