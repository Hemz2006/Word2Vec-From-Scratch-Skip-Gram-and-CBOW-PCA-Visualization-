import os
import numpy as np
from utils import preprocess, build_vocab, generate_training_pairs_skipgram, generate_training_pairs_cbow
from datasets import load_dataset
from sklearn.decomposition import PCA
import matplotlib.pyplot as plt

class Word2Vec:
    def __init__(self, vocab_size, embed_size=100, negative_samples=5, learning_rate=0.025):
        self.vocab_size = vocab_size
        self.embed_size = embed_size
        self.negative_samples = negative_samples
        self.lr = learning_rate
        self.W1 = np.random.uniform(-0.5/embed_size, 0.5/embed_size, (vocab_size, embed_size))
        self.W2 = np.zeros((vocab_size, embed_size))

    def sigmoid(self, x):
        return 1 / (1 + np.exp(-x))

    def get_negative_samples(self, target_idx, word_freq_neg):
        neg_samples = []
        while len(neg_samples) < self.negative_samples:
            neg = np.random.choice(self.vocab_size, p=word_freq_neg)
            if neg != target_idx:
                neg_samples.append(neg)
        return neg_samples

    def train_skipgram(self, training_data, word_freq_neg, epochs=2):
        for epoch in range(epochs):
            loss = 0
            np.random.shuffle(training_data)
            for target, context in training_data:
                target_vec = self.W1[target]
                z = np.dot(self.W2[context], target_vec)
                p_pos = self.sigmoid(z)
                grad_pos = 1 - p_pos

                neg_samples = self.get_negative_samples(context, word_freq_neg)
                p_negs = []
                grad_negs = []

                for neg in neg_samples:
                    z_neg = np.dot(self.W2[neg], target_vec)
                    p_neg = self.sigmoid(-z_neg)
                    p_negs.append(p_neg)
                    grad_negs.append(1 - p_neg)

                self.W2[context] += self.lr * grad_pos * target_vec
                for i, neg in enumerate(neg_samples):
                    self.W2[neg] -= self.lr * grad_negs[i] * target_vec

                grad_in = grad_pos * self.W2[context] - sum(grad_negs[i] * self.W2[neg_samples[i]] for i in range(len(neg_samples)))
                self.W1[target] += self.lr * grad_in

                loss -= (np.log(p_pos) + sum(np.log(p_negs)))
            print(f"Skip-Gram Epoch {epoch+1}/{epochs} Loss: {loss}")

    def train_cbow(self, training_data, word_freq_neg, epochs=2):
        for epoch in range(epochs):
            loss = 0
            np.random.shuffle(training_data)
            for contexts, target in training_data:
                x = np.mean([self.W1[c] for c in contexts], axis=0)
                z = np.dot(self.W2[target], x)
                p_pos = self.sigmoid(z)
                grad_pos = 1 - p_pos

                neg_samples = self.get_negative_samples(target, word_freq_neg)
                p_negs = []
                grad_negs = []

                for neg in neg_samples:
                    z_neg = np.dot(self.W2[neg], x)
                    p_neg = self.sigmoid(-z_neg)
                    p_negs.append(p_neg)
                    grad_negs.append(1 - p_neg)

                self.W2[target] += self.lr * grad_pos * x
                for i, neg in enumerate(neg_samples):
                    self.W2[neg] -= self.lr * grad_negs[i] * x

                grad_in = grad_pos * self.W2[target] - sum(grad_negs[i] * self.W2[neg_samples[i]] for i in range(len(neg_samples)))
                for c in contexts:
                    self.W1[c] += self.lr * grad_in / len(contexts)

                loss -= (np.log(p_pos) + sum(np.log(p_negs)))
            print(f"CBOW Epoch {epoch+1}/{epochs} Loss: {loss}")

def plot_embeddings(embeddings, idx2word, filename, num_words=500):
    pca = PCA(n_components=2)
    reduced = pca.fit_transform(embeddings[:num_words])
    plt.figure(figsize=(14, 12))
    for i in range(num_words):
        plt.scatter(reduced[i, 0], reduced[i, 1])
        plt.annotate(idx2word[i], (reduced[i, 0], reduced[i, 1]), fontsize=8)
    plt.title("PCA of Word Embeddings")
    plt.savefig(filename)
    plt.close()

def main():
    print("Loading dataset")
    dataset = load_dataset("wikitext", "wikitext-103-v1")
    raw_text = "\n".join(dataset["train"]["text"])
    print("Preprocessing text")
    words = preprocess(raw_text)
    words = words[:50000]  
    print(f"Using {len(words)} tokens for training")

    print("Building vocabulary")
    vocab, word2idx, idx2word, word_freq, word_freq_neg = build_vocab(words)
    print(f"Vocabulary size: {len(vocab)}")

    print("Converting words to indices")
    words_idx = [word2idx[w] for w in words if w in word2idx]

    window_size = 2
    print("Generating training pairs (skip-gram)")
    skipgram_pairs = generate_training_pairs_skipgram(words_idx, window_size)
    skipgram_pairs = skipgram_pairs[:20000]  

    print(f"Skip-gram pairs: {len(skipgram_pairs)}")
    print("Generating training pairs (CBOW)")
    cbow_pairs = generate_training_pairs_cbow(words_idx, window_size)
    cbow_pairs = cbow_pairs[:20000]  

    print(f"CBOW pairs: {len(cbow_pairs)}")

    embed_size = 50
    negative_samples = 5
    learning_rate = 0.025
    epochs = 1

    print("Training Skip-Gram model")
    model_sg = Word2Vec(len(vocab), embed_size, negative_samples, learning_rate)
    model_sg.train_skipgram(skipgram_pairs, word_freq_neg, epochs)
    print("Saving Skip-Gram embeddings")
    np.save("embeddings_skipgram.npy", model_sg.W1)
    np.savetxt("embeddings_skipgram.txt", model_sg.W1)

    if not os.path.exists("results"):
        os.makedirs("results")
    print("Plotting Skip-Gram embeddings")
    plot_embeddings(model_sg.W1, idx2word, "results/pca_skipgram.png")

    print("Training CBOW model")
    model_cbow = Word2Vec(len(vocab), embed_size, negative_samples, learning_rate)
    model_cbow.train_cbow(cbow_pairs, word_freq_neg, epochs)
    print("Saving CBOW embeddings")
    np.save("embeddings_cbow.npy", model_cbow.W1)
    np.savetxt("embeddings_cbow.txt", model_cbow.W1)
    print("Plotting CBOW embeddings")
    plot_embeddings(model_cbow.W1, idx2word, "results/pca_cbow.png")

    print("All done. Check 'results/' for PCA plots and working directory for embedding files.")

if __name__ == "__main__":
    main()
