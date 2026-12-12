import numpy as np
from tokenizer import Tokenizer
from mini_language_model1 import MiniLanguageModel
from training_data import trainingData

#Training sentences
trainingData = trainingData

tokenizer = Tokenizer()
tokenizer.fit(trainingData)

#Read question and answer
contextSize = 6
padId = tokenizer.vocabulary["<PAD>"]
X, Y = [], []

for pair in trainingData:
    ids = tokenizer.encode(pair, addSpecTokens=True)
    padded = [padId] * contextSize + ids
    for i in range(len(ids)):
        X.append(padded[i : i + contextSize])
        Y.append(ids[i])

X = np.array(X)
Y = np.array(Y)

#Initialize and Train
model = MiniLanguageModel(
    vocabSize=len(tokenizer.vocabulary),
    contextSize=contextSize,
    embedDim=16,
    hiddenDim=64,
    lr=0.2
)

print("Training chatbot...")
for epoch in range(1500):
    probs = model.forward(X)
    model.backward(Y)

    if (epoch + 1) % 500 == 0:
        loss = -np.mean(np.log(probs[np.arange(len(Y)), Y] + 1e-9))
        print(f"Epoch {epoch + 1} | Loss: {loss:.4f}")

#Chat Loop
print("\nChatbot ready! Type 'quit' to exit.")
while True:
    userPrompt = input("\nYou: ")
    if userPrompt.lower() == "quit":
        break

    #Append
    formattedInput = userPrompt + " |"
    fullText = model.talk(tokenizer, formattedInput, maxTokens = 10000, temperature=0.3)

    #Split
    if "|" in fullText:
        reply = fullText.split("|", 1)[1].strip()
    else:
        reply = fullText

    print("AI:", reply)
