class Tokenizer:
    def __init__(self):
        self.char_to_id = {}
        self.id_to_char = {}
        self.vocab_size = 0

    def fit(self, text: str):
        self.char_to_id.clear()
        self.id_to_char.clear()
        chars = sorted(set(text))
        
        for i, char in enumerate(chars):
            self.char_to_id[char] = i
            self.id_to_char[i] = char
            
        self.vocab_size = len(chars)

    def encode(self, text: str):
        tokens = []
        
        for char in text:
            tokens.append(self.char_to_id[char])
            
        return tokens

    def decode(self, tokens: list[int]):
        chars = []
        for token in tokens:
            chars.append(self.id_to_char[token])
            
        return "".join(chars)