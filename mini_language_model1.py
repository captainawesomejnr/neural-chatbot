import numpy as np

class MiniLanguageModel:
    def __init__(self, vocabSize, contextSize=3, embedDim=16, hiddenDim=32, lr=0.1):
        self.vocabSize = vocabSize
        self.contextSize = contextSize
        self.lr = lr

        # 1. Embedding table: (vocabSize, embedDim)
        self.E = np.random.randn(vocabSize, embedDim) * 0.1

        # 2. Hidden layer takes all context word vectors flattened together
        self.W1 = np.random.randn(contextSize * embedDim, hiddenDim) * 0.1
        self.b1 = np.zeros(hiddenDim)

        # 3. Output layer predicts scores for every word in the vocabulary
        self.W2 = np.random.randn(hiddenDim, vocabSize) * 0.1
        self.b2 = np.zeros(vocabSize)

    def softmax(self, logits):
        exp = np.exp(logits - np.max(logits, axis=1, keepdims=True))
        return exp / np.sum(exp, axis=1, keepdims=True)

    def forward(self, x):
        # x shape: (batchSize, contextSize)
        self.x = x
        batchSize = x.shape[0]

        # Grab embeddings and flatten them into one long vector per example
        self.embedded = self.E[x]  # (batchSize, contextSize, embedDim)
        self.flat = self.embedded.reshape(batchSize, -1)

        # Hidden layer with tanh activation
        self.hidden = np.tanh(self.flat @ self.W1 + self.b1)

        # Output probabilities for every word in vocabulary
        logits = self.hidden @ self.W2 + self.b2
        self.probs = self.softmax(logits)
        return self.probs

    def backward(self, yTrue):
        batchSize = self.x.shape[0]

        # 1. Output layer gradient
        dLogits = self.probs.copy()
        dLogits[np.arange(batchSize), yTrue] -= 1
        dLogits /= batchSize

        dW2 = self.hidden.T @ dLogits
        db2 = np.sum(dLogits, axis=0)

        # 2. Hidden layer gradient (derivative of tanh is 1 - hidden^2)
        dHidden = (dLogits @ self.W2.T) * (1 - self.hidden ** 2)
        dW1 = self.flat.T @ dHidden
        db1 = np.sum(dHidden, axis=0)

        # 3. Embedding gradient
        dFlat = dHidden @ self.W1.T
        dEmbedded = dFlat.reshape(self.embedded.shape)

        dE = np.zeros_like(self.E)
        np.add.at(dE, self.x, dEmbedded)

        # 4. Update all weights
        self.W2 -= self.lr * dW2
        self.b2 -= self.lr * db2
        self.W1 -= self.lr * dW1
        self.b1 -= self.lr * db1
        self.E -= self.lr * dE

    def talk(self, tokenizer, prompt, maxTokens=15, temperature=0.8):
        # Encode prompt without <EOS> so the model continues it
        tokens = tokenizer.encode(prompt, addSpecTokens=False)
        padId = tokenizer.vocabulary["<PAD>"]
        eosId = tokenizer.vocabulary["<EOS>"]

        # Pad the left side if prompt is shorter than contextSize
        context = [padId] * max(0, self.contextSize - len(tokens)) + tokens

        generated = list(tokens)

        for _ in range(maxTokens):
            # Look at the most recent 'contextSize' tokens
            window = np.array([context[-self.contextSize:]])
            probs = self.forward(window)[0]

            # Temperature controls creativity (lower = safer, higher = more random)
            logits = np.log(probs + 1e-9) / temperature
            exp = np.exp(logits - np.max(logits))
            probs = exp / np.sum(exp)

            # Pick the next word ID based on probability
            nextId = np.random.choice(self.vocabSize, p=probs)

            if nextId == eosId:
                break

            generated.append(nextId)
            context.append(nextId)

        return tokenizer.decode(generated)