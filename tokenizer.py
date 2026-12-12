class Tokenizer:
    def __init__(self):
        self.vocabulary = {}
        self.reverseVocabulary = {}

    def tokenize(self, text):
        tokens = []
        currentWord = ""
        text = text.lower()

        for character in text:
            if character.isalnum():
                currentWord += character

            else:
                if currentWord != "":
                    tokens.append(currentWord)
                    currentWord = ""

                if not character.isspace():
                    tokens.append(character)

        if currentWord != "":
            tokens.append(currentWord)

        return tokens
    
    def fit(self, texts):
        #Build dumb ass ai vocab into gigachad lock by getting new vocab from training sentences.
        self.vocabulary = {"<UNK>": 0, "<PAD>": 1, "<BOS>": 2, "<EOS>": 3}

        for text in texts:
            for token in self.tokenize(text):
                if token not in self.vocabulary:
                    self.vocabulary[token] = len(self.vocabulary)

        self.reverseVocabulary = {idx: tok for tok, idx in self.vocabulary.items()}

    def encode(self, text, addSpecTokens = True):
        tokens = self.tokenize(text)
        if addSpecTokens:
            tokens = ["<BOS>"] + tokens + ["<EOS>"]

        return [self.vocabulary.get(tk, self.vocabulary["<UNK>"]) for tk in tokens]

    def padBatch(self, encodedBatch, maxLen = None):
        if maxLen is None:
            maxLen = max(len(seq) for seq in encodedBatch)

        padID = self.vocabulary["<PAD>"]
        padded = []
        
        for seq in encodedBatch:
            if len(seq) < maxLen:
                seq = seq + [padID] * (maxLen - len(seq))
            else:
                seq = seq[:maxLen]
            padded.append(seq)

        return padded


    def decode(self, encodedTokens, skipSpecTokens = True):
        specs = {"<PAD>", "<BOS>", "<EOS>"}
        decodedTokens = []

        for tokenID in encodedTokens:
            token = self.reverseVocabulary.get(tokenID, "<UNK>")
            if skipSpecTokens and token in specs:
                continue
            decodedTokens.append(token)

        return " ".join(decodedTokens)