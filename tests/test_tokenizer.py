import pytest

from arith.data.tokenizer import (
    BOS,
    EOS,
    EQUALS,
    PAD,
    PLUS,
    Tokenizer,
    build_sequence,
    digit_tokenizer,
    modular_tokenizer,
)


def test_special_ids_are_fixed():
    for tok in (digit_tokenizer(), modular_tokenizer(97)):
        assert (tok.pad_id, tok.bos_id, tok.eos_id) == (0, 1, 2)
        assert tok.vocab[:3] == (PAD, BOS, EOS)


def test_vocab_sizes():
    assert digit_tokenizer().vocab_size == 3 + 2 + 10
    assert len(modular_tokenizer(97)) == 3 + 2 + 97


def test_ids_are_stable_across_instances():
    assert modular_tokenizer(13).vocab == modular_tokenizer(13).vocab


def test_roundtrip():
    tok = digit_tokenizer()
    seq = build_sequence(["1", "2"], ["3"], ["1", "5"])
    assert seq == [BOS, "1", "2", PLUS, "3", EQUALS, "1", "5", EOS]
    assert tok.decode(tok.encode(seq)) == seq


def test_decode_skip_special():
    tok = digit_tokenizer()
    ids = tok.encode([BOS, "7", PLUS, "1", EQUALS, "8", EOS, PAD, PAD])
    assert tok.decode(ids, skip_special=True) == ["7", PLUS, "1", EQUALS, "8"]


def test_unknown_token_and_id_raise():
    tok = digit_tokenizer()
    with pytest.raises(ValueError, match="unknown token"):
        tok.encode(["12"])
    with pytest.raises(ValueError, match="out of range"):
        tok.decode([tok.vocab_size])
    with pytest.raises(ValueError, match="out of range"):
        tok.decode([-1])


def test_duplicate_symbols_rejected():
    with pytest.raises(ValueError, match="duplicate"):
        Tokenizer(["a", "a"])
    with pytest.raises(ValueError, match="duplicate"):
        Tokenizer([BOS])


def test_answer_start():
    tok = digit_tokenizer()
    ids = tok.encode(build_sequence(["1", "2", "3"], ["4"], ["1", "2", "7"]))
    start = tok.answer_start(ids)
    assert tok.decode(ids[start:]) == ["1", "2", "7", EOS]
    with pytest.raises(ValueError):
        tok.answer_start(tok.encode([BOS, "1", EOS]))


def test_modular_tokenizer_rejects_bad_modulus():
    with pytest.raises(ValueError):
        modular_tokenizer(1)
