
from tokenizer import Tokenizer
from simple_text_nn import SimpleTextNN
from training_data import trainingData
import numpy as np

texts = trainingData

labels = np.array([1, 1, 1, 0, 0, 0])

tokenizer = Tokenizer()
tokenizer.fit(texts)
encoded = [tokenizer.encode(t) for t in texts]
X = np.array(tokenizer.padBatch(encoded))

nn = SimpleTextNN(
    vocabSize=len(tokenizer.vocabulary),
    embedDim = 8,
    numClasses = 2,
    padIdx=tokenizer.vocabulary["<PAD>"],
    lr = 0.5
)

for epoch in range(10000):
    probs = nn.forward(X)
    nn.backward(labels)

    if (epoch + 1) % 50 == 0:
        loss = -np.mean(np.log(probs[np.arange(len(labels)), labels] + 1e-9))
        print(f"Epoch {epoch + 1} | Loss: {loss:.4f}")

testText = ["This story is wonderful"]
testIds = np.array(tokenizer.padBatch([tokenizer.encode(t) for t in testText]))
prediction = nn.forward(testIds)
print("Prediction (Negative vs Positive):", np.round(prediction[0], 3))