# Word2Vec in NumPy

## Overview
This project implements the core training loop of Word2Vec entirely from scratch using pure Python and NumPy.

## The Approach: Skip-Gram with Negative Sampling (SGNS)
I chose to implement the **Skip-Gram** architecture combined with **Negative Sampling** (SGNS). 

Standard Skip-Gram with a full softmax function is computationally expensive, as it requires updating the weights for every single word in the vocabulary during every training step. Negative sampling solves this by framing the task as a series of binary logistic regression problems:
1. Maximize the dot product (similarity) between the center word and the **true context word** (Target = 1).
2. Minimize the dot product between the center word and **k randomly drawn "negative" words** (Target = 0).

This allows the network to learn semantic representations while only updating a tiny fraction of the weight matrices at a time.

## Dataset
The model is trained on the **`text8`** corpus, a widely used benchmark dataset in NLP consisting of cleaned Wikipedia text. 

**Data Processing:**
* **Vocabulary Limiting:** The vocabulary is restricted to the top 10,000 most frequent words to maintain memory efficiency.
* **Memory Management:** Instead of loading many training pairs at once, the project uses a Python `yield` generator (`generate_batches`) to dynamically slide a window over the text and stream batches to the training loop.
* **Unigram Distribution:** Negative samples are drawn based on their frequency in the corpus, raised to the power of 0.75. This is a standard trick introduced by Tomas Mikolov (creator of word2vec) to slightly penalize ultra-frequent words (like "the") and give rarrer words a fair chance of being sampled.

## Implementation Details
* **Two-Matrix Architecture:** The model initializes two separate weight matrices: a Center Matrix and a Context Matrix. This prevents the mathematical instability of a word trying to update its own vector through a self-dot-product.

* **Hyperparameters:**
    * Embedding Dimension: 50
    * Window Size: 2 (looking 2 words backward and forward)
    * Negative Samples (k): 5
    * Learning Rate: 0.025
    * Epochs: 3

## Training Loss
During training, the binary cross-entropy loss quickly drops from an initial random state and plateaus around ~2.0.

## Visualization & Results
To check if the model successfully learned semantic relationships, the final 50-dimensional word embeddings were reduced to 2 dimensions using Principal Component Analysis (PCA) and plotted. 

![Word2Vec PCA Plot](pca_plot.png)

As seen in the scatter plot, the model formed distinct semantic clusters.

* **Colors (Top):** `red`, `blue`, `green`, `yellow`, and `black` form a tight, isolated cluster.
* **Technology (Bottom Left):** `computer`, `software`, `hardware`, and `video` are grouped perfectly together.
* **Geography (Bottom Right):** `france`, `italy`, `japan`, and `india` are distinctly separated as nations.
* **Royalty (Right):** `king`, `queen`, `prince`, `duke`, and `tsar` form a clear monarchy cluster.


## Project Structure
The code is organized in the following files:
* `dataset.py`: Handles loading the corpus, building the vocabulary, and generating batches.
* `word2vec.py`: Contains the sigmoid function, forward pass, loss calculation, and vectorized gradient descent.
* `evaluate.py`: Calculates Cosine Similarity to find the closest semantic neighbors.
* `visualize.py`: Uses PCA and Matplotlib to project the 50D vectors onto a 2D scatter plot.
* `main.py`: The orchestrator script that runs the training loop and saves the final embeddings.

## How to Run
1. Ensure you have the required libraries installed: `pip install numpy matplotlib scikit-learn`
2. Download the `text8` dataset and place it in the root directory.
3. Run the main script to train the model:
   ```bash
   python main.py