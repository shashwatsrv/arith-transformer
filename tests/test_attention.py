import pytest
import torch
import torch.nn.functional as F

from arith.models.attention import MLP, CausalSelfAttention, LayerNorm
from arith.models.positional import (
    LearnedPositionalEmbedding,
    RotaryEmbedding,
    SinusoidalPositionalEncoding,
    rotate_half,
    sinusoidal_table,
)


@pytest.fixture(autouse=True)
def seed():
    torch.manual_seed(0)


def test_layernorm_matches_torch():
    ln = LayerNorm(16)
    with torch.no_grad():
        ln.weight.normal_()
        ln.bias.normal_()
    x = torch.randn(4, 7, 16) * 3 + 1
    ref = F.layer_norm(x, (16,), ln.weight, ln.bias, ln.eps)
    torch.testing.assert_close(ln(x), ref)


def test_attention_matches_reference_sdpa():
    attn = CausalSelfAttention(d_model=32, n_heads=4).eval()
    x = torch.randn(3, 9, 32)
    q, k, v = attn.qkv(x).split(32, dim=-1)
    q, k, v = (t.view(3, 9, 4, 8).transpose(1, 2) for t in (q, k, v))
    ref = F.scaled_dot_product_attention(q, k, v, is_causal=True)
    ref = attn.out(ref.transpose(1, 2).reshape(3, 9, 32))
    torch.testing.assert_close(attn(x), ref, rtol=1e-5, atol=1e-5)


def test_attention_weights_are_causal_and_normalized():
    attn = CausalSelfAttention(d_model=32, n_heads=4, rope=RotaryEmbedding(8)).eval()
    _, w = attn(torch.randn(2, 6, 32), return_attn=True)
    assert w.shape == (2, 4, 6, 6)
    assert torch.all(w.triu(diagonal=1) == 0)
    torch.testing.assert_close(w.sum(-1), torch.ones(2, 4, 6))


@pytest.mark.parametrize("use_rope", [False, True])
def test_attention_is_causal(use_rope):
    attn = CausalSelfAttention(32, 4, rope=RotaryEmbedding(8) if use_rope else None).eval()
    x = torch.randn(1, 8, 32)
    y = attn(x)
    x2 = x.clone()
    x2[:, 5] += torch.randn(32)
    y2 = attn(x2)
    torch.testing.assert_close(y[:, :5], y2[:, :5])
    assert not torch.allclose(y[:, 5:], y2[:, 5:])


def test_attention_rejects_indivisible_heads():
    with pytest.raises(ValueError):
        CausalSelfAttention(30, 4)


def test_mlp_shape():
    assert MLP(16, 64)(torch.randn(2, 5, 16)).shape == (2, 5, 16)


# --- positional encodings ---------------------------------------------------


def test_sinusoidal_values():
    t = sinusoidal_table(50, 16)
    assert t.shape == (50, 16)
    torch.testing.assert_close(t[0, 0::2], torch.zeros(8))
    torch.testing.assert_close(t[0, 1::2], torch.ones(8))
    # first pair has frequency 1: PE[p, 0] = sin(p)
    torch.testing.assert_close(t[:, 0], torch.sin(torch.arange(50.0)))
    assert t.abs().max() <= 1.0


def test_sinusoidal_has_no_params_and_any_length():
    pe = SinusoidalPositionalEncoding(16)
    assert sum(p.numel() for p in pe.parameters()) == 0
    assert pe(torch.arange(1000)).shape == (1000, 16)
    torch.testing.assert_close(pe(torch.arange(10)), pe(torch.arange(20))[:10])


def test_sinusoidal_rejects_odd_dim():
    with pytest.raises(ValueError):
        sinusoidal_table(4, 15)


def test_learned_raises_past_max_len():
    pe = LearnedPositionalEmbedding(12, 8)
    assert pe(torch.arange(12)).shape == (12, 8)
    with pytest.raises(ValueError, match="exceeds learned table"):
        pe(torch.arange(13))


def test_rotate_half():
    x = torch.tensor([1.0, 2.0, 3.0, 4.0])
    torch.testing.assert_close(rotate_half(x), torch.tensor([-3.0, -4.0, 1.0, 2.0]))


def test_rope_position_zero_is_identity_and_norm_is_preserved():
    rope = RotaryEmbedding(16)
    q, k = torch.randn(2, 3, 10, 16), torch.randn(2, 3, 10, 16)
    qr, kr = rope(q, k)
    torch.testing.assert_close(qr[:, :, 0], q[:, :, 0])
    torch.testing.assert_close(qr.norm(dim=-1), q.norm(dim=-1))
    torch.testing.assert_close(kr.norm(dim=-1), k.norm(dim=-1))


def test_rope_scores_depend_only_on_relative_position():
    rope = RotaryEmbedding(16)
    T = 20
    q = torch.randn(16).expand(1, 1, T, 16)  # same query vector at every position
    k = torch.randn(16).expand(1, 1, T, 16)
    qr, kr = rope(q, k)
    s = (qr @ kr.transpose(-2, -1))[0, 0]  # s[m, n] = <R_m q, R_n k>
    for shift in (1, 5, 9):
        torch.testing.assert_close(s[: T - shift, : T - shift], s[shift:, shift:], rtol=1e-4, atol=1e-4)
    # and it is not trivially constant
    assert not torch.allclose(s[0, 0], s[5, 0])


def test_rope_rejects_odd_head_dim():
    with pytest.raises(ValueError):
        RotaryEmbedding(7)
