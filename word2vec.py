import numpy as np
from data_preparation import generate_batches

def sigmoid(x):
    x = np.clip(x, -10, 10)
    return 1.0 / (1.0 + np.exp(-x))

def train_step(center_idx, context_idx, neg_indices, W_center, W_context, lr=0.025):
    v_c = W_center[center_idx]               
    v_true = W_context[context_idx]          
    v_negs = W_context[neg_indices]          
    
    # Forward Pass
    z_true = np.dot(v_c, v_true)
    p_true = sigmoid(z_true)
    
    z_negs = np.dot(v_negs, v_c) 
    p_negs = sigmoid(z_negs)
    
    # Errors
    e_true = p_true - 1.0                    
    e_negs = p_negs - 0.0                    
    
    # Backward Pass (Gradients)
    grad_v_true = e_true * v_c 
    grad_v_negs = np.outer(e_negs, v_c)      
    grad_v_c = (e_true * v_true) + np.dot(e_negs, v_negs) 
    
    # Update Weights
    W_context[context_idx] -= lr * grad_v_true
    W_context[neg_indices] -= lr * grad_v_negs
    W_center[center_idx] -= lr * grad_v_c
    
    loss = -np.log(p_true + 1e-7) - np.sum(np.log(1.0 - p_negs + 1e-7))
    return loss

def train_model(data, unigram_dist, vocab_size, dim=50, epochs=1, window_size=2, k=5, lr=0.025):
    print(f"\nInitializing matrices (Vocab: {vocab_size}, Dim: {dim})...")
    W_center = np.random.uniform(-0.5, 0.5, (vocab_size, dim)) / dim
    W_context = np.random.uniform(-0.5, 0.5, (vocab_size, dim)) / dim
    
    for epoch in range(epochs):
        print(f"\n--- Epoch {epoch + 1}/{epochs} ---")
        total_loss = 0
        pair_count = 0
        
        batch_stream = generate_batches(data, unigram_dist, window_size, k)
        
        for center_idx, context_idx, neg_indices in batch_stream:
            loss = train_step(center_idx, context_idx, neg_indices, W_center, W_context, lr)
            total_loss += loss
            pair_count += 1

            # Print statement of loss every 500k pairs
            if pair_count % 500000 == 0:
                print(f"Processed {pair_count:,} pairs... Avg Loss: {total_loss / 500000:.4f}")
                total_loss = 0 
                
    print("Training complete")
    return W_center