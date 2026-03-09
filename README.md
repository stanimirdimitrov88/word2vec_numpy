# Word2Vec in NumPy

## Overview
This project implements the core training loop of Word2Vec entirely from scratch using pure Python and NumPy.

## The Approach: Skip-Gram with Negative Sampling (SGNS)
I chose to implement the **Skip-Gram** architecture combined with **Negative Sampling** (SGNS). 

### Training Implementation Details
* **Two-Matrix Architecture:** The model initializes two separate weight matrices: a Center Matrix and a Context Matrix. This prevents the mathematical instability of a word trying to update its own vector through a self-dot-product.
* **Per Batch:** The sliding window generator yields a center word, one true context word, and k negative samples (drawn from a unigram distribution raised to the 0.75 power).
* **The Loss Function (BCE):** The model relies on Binary Cross-Entropy. It attempts to maximize the probability of the true context pair (target = 1) while minimizing the probability of the k negative pairs (target = 0).
* **Gradients & Updates:** During the backward pass, gradients are computed via the chain rule. To avoid slow Python loops, the gradients for all k negative samples are computed simultaneously using NumPy's vectorized outer products (`np.outer`). The gradients from the true context and all negative contexts are accumulated to perform a single, unified weight update on the center vector.
* **Epochs:** The model iterates over the processed text multiple times (in this case it is trained for 3 epochs).

* **Hyperparameters:** The following hyperparameters were selected to demonstrate a functional implementation within a reasonable training time. They were chosen based on standard Word2Vec conventions rather than exhaustive hyperparameter tuning:

    * Embedding Dimension: 50
    * Window Size: 2 (looking 2 words backward and forward)
    * Negative Samples (k): 5
    * Learning Rate: 0.025
    * Epochs: 3


## Dataset
The model is trained on the **`text8`** corpus, a widely used benchmark dataset in NLP consisting of cleaned Wikipedia text. 

**Data Processing:**
* **Vocabulary Limiting:** The vocabulary is restricted to the top 10,000 most frequent words to maintain memory efficiency.
* **Unigram Distribution:** Negative samples are drawn based on their frequency in the corpus, raised to the power of 0.75. This is a standard trick introduced by Tomas Mikolov (creator of word2vec) to slightly penalize ultra-frequent words (like "the") and give rarrer words a fair chance of being sampled.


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
* `data_preparation.py`: Handles loading the corpus, building the vocabulary, and generating batches.
* `word2vec.py`: Contains the sigmoid function, forward pass, loss calculation, and vectorized gradient descent.
* `evaluate.py`: Calculates Cosine Similarity to find the closest semantic neighbors.
* `visualization.py`: Uses PCA and Matplotlib to project the 50D vectors onto a 2D scatter plot.
* `main.py`: The orchestrator script that runs the training loop and saves the final embeddings.

## Running the Code
This project uses [uv](https://docs.astral.sh/uv) for Python package management.

1. **Install `uv`** (if you don't have it installed already):
   ```bash
   curl -LsSf "https://""astral.sh/uv/install.sh" | sh

2. Create a virtual environment and install dependencies:
   ```bash
   uv venv
   uv pip install -r requirements.txt

3. Run the training loop:
   ```bash
   uv run main.py

4. Visualize
After training completes, you can generate the colored PCA cluster plot
   ```bash
   uv run visualization.py