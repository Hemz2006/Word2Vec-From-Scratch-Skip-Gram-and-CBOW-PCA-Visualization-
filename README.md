# Word2Vec From Scratch

## Important Note
If your local PC has low performance or limited resources, running this code may take a very long time or cause crashes.  
It is **highly recommended to run the code on Google Colab** or another virtual environment with better hardware (including GPUs) to ensure smooth execution. And I have zipped all the folders for fitting the 10mb folder size limit. So, make sure you unzip all the folders.

---

## Overview
This project implements the Skip-Gram and CBOW Word2Vec models from scratch using Python and NumPy with Negative Sampling. It trains word embeddings on the large-scale WikiText-103 dataset provided by the HuggingFace `datasets` library. The learned embeddings for both models are saved and visualized using PCA to show meaningful word relationships.

---

## Dependencies

The following Python packages are required:

- numpy
- datasets
- matplotlib
- scikit-learn

You can install them using:

```bash
pip install numpy datasets matplotlib scikit-learn
```

---

## How to Run

1. Clone or download the project folder containing:
   - `word2vec_from_scratch.py`
   - `utils.py`

2. Run the training script:

```bash
python word2vec_from_scratch.py
```

This will:
- Automatically download and preprocess the WikiText-103 dataset (100+ million tokens).
- Generate training pairs for both Skip-Gram and CBOW models.
- Train both models with Negative Sampling loss.
- Save embeddings as `embeddings_skipgram.npy`, `embeddings_skipgram.txt`, `embeddings_cbow.npy`, and `embeddings_cbow.txt`.
- Generate PCA visualizations saved at `results/pca_skipgram.png` and `results/pca_cbow.png`.

---

## Running on Google Colab

- Upload both `word2vec_from_scratch.py` and `utils.py` files:

```python
from google.colab import files
uploaded = files.upload()  
```

- Install dependencies:

```bash
!pip install numpy datasets matplotlib scikit-learn
```

- Run the script:

```bash
!python word2vec_from_scratch.py
```

- Download generated files:

```python
from google.colab import files
files.download('embeddings_skipgram.npy')
files.download('embeddings_skipgram.txt')
files.download('embeddings_cbow.npy')
files.download('embeddings_cbow.txt')
files.download('results/pca_skipgram.png')
files.download('results/pca_cbow.png')
```

---

## Project Details

### Dataset

WikiText-103 — a large text corpus of over 100 million tokens, sourced from English Wikipedia articles.

### Preprocessing

- Text lowercased and punctuation removed.
- Tokenized into words.
- Training pairs created using a sliding window of size 2.

### Model

- Skip-Gram and CBOW neural networks implemented with two weight matrices each.
- Use Negative Sampling instead of full Softmax for output layer.
- Trained with gradient descent over all pairs.

### Outputs

- Learned word vectors saved separately for Skip-Gram and CBOW.
- PCA visualizations of top 500 words for both models show semantic closeness.


## Notes

- Training on the full WikiText-103 dataset can take considerable time.
- Modify subset size or number of epochs in `word2vec_from_scratch.py` to speed up experimentation.
- After training, explore embeddings for various NLP tasks or visualizations.


