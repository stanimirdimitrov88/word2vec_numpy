import numpy as np
import json
from data_preparation import load_half_text8
from word2vec import train_model
from evaluate import get_similar_words

if __name__ == "__main__":
    # Update filepath if needed
    data, word2idx, idx2word, unigram_dist = load_half_text8('text8', vocab_size=10000)
    
    # Train word2vec
    embeddings = train_model(
        data=data, 
        unigram_dist=unigram_dist, 
        vocab_size=10000, 
        dim=50,
        epochs=3,
        window_size=2, 
        k=5, 
        lr=0.025
    )
    
    # Evaluate the Results
    test_words = ['king', 'france', 'computer', 'science']
    
    for word in test_words:
        get_similar_words(word, embeddings, word2idx, idx2word, top_n=5)

    # Save the embedding matrix
    np.save("word2vec_embeddings.npy", embeddings)
    
    with open("word2idx.json", "w") as f:
        json.dump(word2idx, f)
        
    print("Saved")