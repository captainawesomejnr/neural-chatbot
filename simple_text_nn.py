import numpy as np

class SimpleTextNN:
    def __init__(self, vocabSize, embedDim, numClasses, padIdx = 1, lr = 0.1):
        self.padIdx = padIdx
        self.lr = lr

        self.E = np.random.randn(vocabSize, embedDim) * 0.1
        self.E[padIdx] = 0.0

        self.W = np.random.randn(embedDim, numClasses) * 0.1
        self.B = np.zeros(numClasses)

    def softmax(self, logits):
        exp = np.exp(logits - np.max(logits, axis = 1, keepdims = True))
        return exp / np.sum(exp, axis = 1, keepdims = True)

    def forward(self, x):
        self.x = x
        self.embedded = self.E[x]
        self.pooled = np.mean(self.embedded, axis = 1)

        logits = self.pooled @ self.W + self.B
        self.probs = self.softmax(logits)
        return self.probs

    def backward(self, yTrue):
        batchSize, seqLen = self.x.shape

        dLogits = self.probs.copy()
        dLogits[np.arange(batchSize), yTrue] -= 1
        dLogits /= batchSize

        dW = self.pooled.T @ dLogits
        dB = np.sum(dLogits, axis = 0)

        dPooled = dLogits @ self.W.T
        dEmbedded = np.repeat(dPooled[:, np.newaxis, :], seqLen, axis = 1) / seqLen

        dE = np.zeros_like(self.E)
        np.add.at(dE, self.x, dEmbedded)
        dE[self.padIdx]

        self.W -= self.lr * dW
        self.B -= self.lr * dB
        self.E -= self.lr * dE