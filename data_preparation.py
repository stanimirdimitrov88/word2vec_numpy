import numpy as np
from collections import Counter

def load_half_text8(file_path, vocab_size=10000):
    with open(file_path, 'r') as f:
        text = f.read() 
        
    # Split dataset into a list of words
    words = text.split()

    # Slice list in half
    halfway_mark = len(words) // 2
    words = words[:halfway_mark]
    
    word_counts = Counter(words)
    top_words = word_counts.most_common(vocab_size)

    # Create word to index and index to word mappings
    word2idx = {word: i for i, (word, _) in enumerate(top_words)}
    idx2word = {i: word for i, (word, _) in enumerate(top_words)}
    
    data = [word2idx[word] for word in words if word in word2idx]
    print(f"Dataset size after removing rare words: {len(data):,}")

    counts = np.array([count for _, count in top_words])
    pow_counts = counts ** 0.75
    unigram_dist = pow_counts / pow_counts.sum()

    return data, word2idx, idx2word, unigram_dist

def generate_batches(data, unigram_dist, window_size=2, k=5):
    for i in range(len(data)):
        center_word = data[i]
        # boundaries of the window
        start = max(0, i - window_size)
        end = min(len(data), i + window_size + 1)
        
        for j in range(start, end):
            if i != j:
                context_word = data[j]
                negatives = np.random.choice(len(unigram_dist), size=k, p=unigram_dist)
                yield center_word, context_word, negatives


