import pytest
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from arith.data.modular import all_pairs, format_modular
from arith.data.tokenizer import modular_tokenizer
from arith.data.torch_data import IGNORE_INDEX, ArithDataset, Collator
from arith.models.baselines import CausalMLP, LSTMBaseline
from arith.models.positional import POS_ENCODINGS
from arith.models.transformer import Transformer, TransformerConfig

VOCAB = 20


@pytest.fixture(autouse=True)
def seed():
    torch.manual_seed(0)


def tiny_transformer(pos, **kw):
    cfg = TransformerConfig(vocab_size=VOCAB, d_model=32, n_layers=2, n_heads=4, pos_encoding=pos, max_len=16, **kw)
    return Transformer(cfg)


def all_models():
    models = {f"transformer-{p}": tiny_transformer(p) for p in POS_ENCODINGS}
    models["mlp"] = CausalMLP(VOCAB, max_len=16, d_embed=8, d_hidden=32)
    models["lstm"] = LSTMBaseline(VOCAB, d_model=32)
    return models


@pytest.mark.parametrize("name", list(all_models()))
def test_output_shape(name):
    model = all_models()[name].eval()
    assert model(torch.randint(0, VOCAB, (3, 11))).shape == (3, 11, VOCAB)


@pytest.mark.parametrize("name", list(all_models()))
def test_models_are_causal(name):
    """Changing token j must not change the logits at any position < j."""
    model = all_models()[name].eval()
    x = torch.randint(0, VOCAB, (2, 12))
    j = 7
    x2 = x.clone()
    x2[:, j] = (x[:, j] + 1) % VOCAB
    with torch.no_grad():
        y, y2 = model(x), model(x2)
    torch.testing.assert_close(y[:, :j], y2[:, :j])
    assert not torch.allclose(y[:, j:], y2[:, j:])


def test_return_attn():
    model = tiny_transformer("rope").eval()
    logits, attns = model(torch.randint(0, VOCAB, (2, 9)), return_attn=True)
    assert logits.shape == (2, 9, VOCAB)
    assert len(attns) == 2 and all(a.shape == (2, 4, 9, 9) for a in attns)


def test_positional_param_counts():
    n = {p: tiny_transformer(p).num_params() for p in POS_ENCODINGS}
    assert n["sinusoidal"] == n["rope"] == n["none"]
    assert n["learned"] == n["none"] + 16 * 32


def test_tied_embeddings_share_weights():
    untied, tied = tiny_transformer("rope"), tiny_transformer("rope", tie_embeddings=True)
    assert tied.head.weight is tied.tok_emb.weight
    assert untied.num_params() - tied.num_params() == VOCAB * 32


def test_learned_pe_fails_past_max_len():
    with pytest.raises(ValueError):
        tiny_transformer("learned")(torch.zeros(1, 17, dtype=torch.long))


@pytest.mark.parametrize("pos", ["sinusoidal", "rope", "none"])
def test_parameter_free_pe_runs_past_training_length(pos):
    assert tiny_transformer(pos)(torch.zeros(1, 40, dtype=torch.long)).shape == (1, 40, VOCAB)


def test_bad_config_rejected():
    with pytest.raises(ValueError):
        TransformerConfig(vocab_size=10, pos_encoding="alibi")


# --- end-to-end: can each model memorize a small modular-addition batch? -----


def modular_batch(p=11, n=48):
    tok = modular_tokenizer(p)
    exs = all_pairs(p)[:: max(1, p * p // n)][:n]
    ds = ArithDataset.from_examples(tok, exs, format_modular)
    batch = next(iter(DataLoader(ds, batch_size=len(ds), collate_fn=Collator(tok.pad_id))))
    return tok, batch


def answer_accuracy(logits, targets):
    mask = targets != IGNORE_INDEX
    correct = (logits.argmax(-1) == targets) | ~mask
    return correct.all(dim=1).float().mean().item()


def build(name, vocab):
    if name.startswith("transformer-"):
        cfg = TransformerConfig(vocab_size=vocab, d_model=64, n_layers=1, n_heads=4, pos_encoding=name.split("-")[1], max_len=8)
        return Transformer(cfg)
    if name == "mlp":
        return CausalMLP(vocab, max_len=6, d_embed=32, d_hidden=128)
    return LSTMBaseline(vocab, d_model=64)


@pytest.mark.parametrize("name", [f"transformer-{p}" for p in POS_ENCODINGS] + ["mlp", "lstm"])
def test_overfits_small_batch(name):
    tok, batch = modular_batch()
    model = build(name, tok.vocab_size)
    opt = torch.optim.AdamW(model.parameters(), lr=3e-3, weight_decay=0.0)
    x, y = batch["input_ids"], batch["targets"]
    for _ in range(400):
        loss = F.cross_entropy(model(x).flatten(0, 1), y.flatten(), ignore_index=IGNORE_INDEX)
        opt.zero_grad()
        loss.backward()
        opt.step()
    model.eval()
    with torch.no_grad():
        assert answer_accuracy(model(x), y) == 1.0, f"final loss {loss.item():.4f}"


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
def test_autocast_forward_backward_on_gpu(dtype):
    model = tiny_transformer("rope").cuda()
    x = torch.randint(0, VOCAB, (4, 12), device="cuda")
    with torch.autocast("cuda", dtype=dtype):
        logits = model(x)
        loss = F.cross_entropy(logits.flatten(0, 1).float(), x.flatten())
    loss.backward()
    assert torch.isfinite(loss)
    assert all(torch.isfinite(p.grad).all() for p in model.parameters() if p.grad is not None)
