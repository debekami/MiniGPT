from minigpt.tokenizer.character import Tokenizer

text = "kot pije mleko"

tokenizer = Tokenizer()
tokenizer.fit(text)

print("Vocabulary size:", tokenizer.vocab_size)

print("\nCharacter to ID:")
print(tokenizer.char_to_id)

print("\nID to character:")
print(tokenizer.id_to_char)

encoded = tokenizer.encode(text)

print("\nEncoded:")
print(encoded)

decoded = tokenizer.decode(encoded)

print("\nDecoded:")
print(decoded)

print("\nRound-trip correct:", decoded == text)