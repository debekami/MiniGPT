import pytest

from minigpt.tokenizer.bpe import BPETokenizer


def test_roundtrip_ascii():
    tok = BPETokenizer()
    tok.fit("hello hello hello world", vocab_size=300)
    text = "hello world"
    ids = tok.encode(text)
    assert tok.decode(ids) == text


def test_roundtrip_polish():
    tok = BPETokenizer()
    tok.fit("Wokulski był w Paryżu. Łódź też.", vocab_size=400)
    text = "Wokulski był w Paryżu."
    ids = tok.encode(text)
    assert tok.decode(ids) == text


def test_unknown_char():
    tok = BPETokenizer()
    tok.fit("abc", vocab_size=256)
    ids = tok.encode("ąę")  # nie było w treningu
    assert tok.decode(ids) == "ąę"  # bajty -> UTF-8 działa


def test_vocab_size_respected():
    tok = BPETokenizer()
    tok.fit("abcdefghij" * 100, vocab_size=300)
    assert 256 < tok.vocab_size <= 300


def test_save_load_roundtrip():
    tok = BPETokenizer()
    tok.fit("hello hello hello world", vocab_size=300)
    data = tok.save()

    tok2 = BPETokenizer.load(data)

    text = "hello world"
    assert tok.encode(text) == tok2.encode(text)
    assert tok2.decode(tok2.encode(text)) == text


def test_vocab_size_too_small():
    tok = BPETokenizer()
    with pytest.raises(ValueError):
        tok.fit("abc", vocab_size=100)


def test_train_twice_raises():
    tok = BPETokenizer()
    tok.fit("abcabcabc", vocab_size=260)   # > 256, coś się scali
    with pytest.raises(RuntimeError):
        tok.fit("abcabcabc", vocab_size=270)