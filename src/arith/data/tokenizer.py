"""Tokenizer shared by the arithmetic tasks.

A Tokenizer is a fixed, ordered vocabulary: three special tokens followed by the
task's symbols. Ids depend only on the symbol list, so a checkpoint stays
decodable as long as the tokenizer is rebuilt with the same factory arguments.

Every task uses the same sequence layout:

    <bos> A + B = C <eos>

where A, B, C are one or more tokens each. The loss is taken on C and <eos>;
`answer_start` returns the index of the first token of C.
"""

from __future__ import annotations

from collections.abc import Iterable, Sequence

PAD = "<pad>"
BOS = "<bos>"
EOS = "<eos>"
PLUS = "+"
EQUALS = "="
SPECIAL_TOKENS = (PAD, BOS, EOS)
DIGITS = tuple("0123456789")


class Tokenizer:
    def __init__(self, symbols: Sequence[str]):
        vocab = (*SPECIAL_TOKENS, *symbols)
        if len(set(vocab)) != len(vocab):
            raise ValueError("vocabulary contains duplicate tokens")
        self.vocab: tuple[str, ...] = vocab
        self._ids = {tok: i for i, tok in enumerate(vocab)}
        self.pad_id = self._ids[PAD]
        self.bos_id = self._ids[BOS]
        self.eos_id = self._ids[EOS]
        self.special_ids = frozenset(self._ids[t] for t in SPECIAL_TOKENS)

    def __len__(self) -> int:
        return len(self.vocab)

    @property
    def vocab_size(self) -> int:
        return len(self.vocab)

    def token_to_id(self, token: str) -> int:
        try:
            return self._ids[token]
        except KeyError:
            raise ValueError(f"unknown token {token!r}") from None

    def encode(self, tokens: Iterable[str]) -> list[int]:
        return [self.token_to_id(t) for t in tokens]

    def decode(self, ids: Iterable[int], skip_special: bool = False) -> list[str]:
        out = []
        for i in ids:
            if not 0 <= i < len(self.vocab):
                raise ValueError(f"id {i} out of range for vocab of size {len(self.vocab)}")
            if skip_special and i in self.special_ids:
                continue
            out.append(self.vocab[i])
        return out

    def answer_start(self, ids: Sequence[int]) -> int:
        """Index of the first answer token: the position right after the first '='."""
        eq = self._ids[EQUALS]
        for pos, i in enumerate(ids):
            if i == eq:
                return pos + 1
        raise ValueError("sequence has no '=' token")


def build_sequence(a: Sequence[str], b: Sequence[str], c: Sequence[str]) -> list[str]:
    """Lay out <bos> a + b = c <eos> as a token list."""
    return [BOS, *a, PLUS, *b, EQUALS, *c, EOS]


def modular_tokenizer(p: int) -> Tokenizer:
    """One token per residue 0..p-1, plus '+' and '='."""
    if p < 2:
        raise ValueError(f"modulus must be >= 2, got {p}")
    return Tokenizer([PLUS, EQUALS, *(str(r) for r in range(p))])


def digit_tokenizer() -> Tokenizer:
    """One token per decimal digit, plus '+' and '='."""
    return Tokenizer([PLUS, EQUALS, *DIGITS])
