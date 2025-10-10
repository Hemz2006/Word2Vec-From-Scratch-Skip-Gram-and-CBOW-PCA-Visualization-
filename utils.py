import string
from collections import Counter
import numpy as np

def preprocess(text):
    text = text.lower()
    text = text.translate(str.maketrans('', '', string.punctuation))
    words = text.split()
    return words

def build_vocab(words):
    count = Counter(words)
    vocab = sorted(count.keys())
    word2idx = {w: i for i, w in enumerate(vocab)}
    idx2word = {i: w for w, i in word2idx.items()}
    word_freq = np.array([count[w] for w in vocab], dtype=np.float32)
    word_freq /= word_freq.sum()
    word_freq_neg = np.power(word_freq, 0.75)
    word_freq_neg /= word_freq_neg.sum()
    return vocab, word2idx, idx2word, word_freq, word_freq_neg

def generate_training_pairs_skipgram(words_idx, window_size):
    pairs = []
    for i in range(window_size, len(words_idx)-window_size):
        target = words_idx[i]
        context = words_idx[i-window_size:i] + words_idx[i+1:i+window_size+1]
        for ctx_word in context:
            pairs.append((target, ctx_word))
    return pairs

def generate_training_pairs_cbow(words_idx, window_size):
    pairs = []
    for i in range(window_size, len(words_idx)-window_size):
        context = words_idx[i-window_size:i] + words_idx[i+1:i+window_size+1]
        target = words_idx[i]
        pairs.append((context, target))
    return pairs
