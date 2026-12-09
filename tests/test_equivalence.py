"""The fast decoder must compute what Theta's reference path computes: same tokens, same weights, same gradients."""

import pytest
import torch

from theta_perf.env import DEVICE, load_pipeline
from theta_perf.fastdecode import LatentDecoder, build_index
from theta_perf.lopt import SmallCNN

BACKBONE = "theta-200M"


@pytest.fixture(scope="module")
def pipe():
    return load_pipeline(BACKBONE)


def _cnn():
    torch.manual_seed(0)
    return {k: v.detach() for k, v in SmallCNN().state_dict().items()}


def _resnet_prefix(max_windows=2):
    """The leading tensors of a ResNet-18 that fit in max_windows windows (multi-window, padded last window)."""
    import torchvision

    torch.manual_seed(0)
    full = torchvision.models.resnet18(num_classes=10).state_dict()
    out, tokens = {}, 0
    for k, v in full.items():
        if not v.is_floating_point():
            out[k] = v
            continue
        rows = 1 if v.ndim <= 1 else v.shape[0]
        width = v.numel() // rows
        n = -(-v.numel() // 256) if width <= 2 else rows * -(-width // 256)
        if tokens + n > max_windows * 2048:
            break
        out[k], tokens = v.detach(), tokens + n
    return out


def _windows(pipe, state_dict, trim):
    from theta.windowing import Window

    windows = pipe.prepare_state(state_dict)
    if trim:   # the train notebook drops the padding of its single window
        w = windows[0]
        n = int(w.mask.any(dim=-1).sum())
        windows = [Window(w.tokens[:n], w.mask[:n], w.pos[:n], {k: v[:n] for k, v in w.signals.items()})]
    return windows


@pytest.mark.parametrize("case", ["cnn", "resnet18-prefix"])
def test_fast_decoder_matches_reference(pipe, case):
    from theta.windowing import Window, to_state_dict

    state_dict, trim = (_cnn(), True) if case == "cnn" else (_resnet_prefix(), False)
    windows = _windows(pipe, state_dict, trim)
    model = pipe.model
    ae = model.autoencoder
    pos = torch.stack([w.pos for w in windows]).to(DEVICE)
    sig = {k: torch.stack([w.signals[k] for w in windows]).to(DEVICE) for k in windows[0].signals}
    with torch.no_grad():
        z = torch.stack(model.encode([w.tokens for w in windows], [w.pos for w in windows],
                                     signals=[w.signals for w in windows])).to(DEVICE)
    z = z + 0.1 * torch.randn_like(z)

    z_ref = z.clone().requires_grad_()
    ref = ae.decoder(z_ref, pos, ae._conditions("decoder", ae._prepare_signals(sig, "decoder", len(windows))))
    g = torch.randn_like(ref)
    (ref * g).sum().backward()      # one autograd graph alive at a time (math attention on small GPUs)
    ref = ref.detach()
    dec = LatentDecoder(model, windows, state_dict, pipe.tokenizer, DEVICE)
    z_fast = z.clone().requires_grad_()
    fast = dec.tokens(z_fast)
    assert (fast - ref).abs().max().item() <= 1e-4 * ref.abs().max().item()
    (fast * g).sum().backward()
    assert (z_fast.grad - z_ref.grad).abs().max().item() <= 1e-4 * z_ref.grad.abs().max().item()

    tokens = ref.detach()
    want = to_state_dict([Window(t, w.mask, w.pos) for t, w in zip(tokens.cpu(), windows)], state_dict, pipe.tokenizer)
    got = dec.weights(tokens)
    assert set(got) == {k for k, v in state_dict.items() if v.is_floating_point() and v.numel()}
    for k, v in got.items():
        assert v.shape == want[k].shape and v.dtype == want[k].dtype
        assert torch.equal(v.cpu(), want[k]), k


def test_index_is_the_detokenizer_bitwise(pipe):
    """build_index is Theta's detokeniser applied to token indices, so gather(tokens) == detokenize(tokens)."""
    from theta.windowing import Window, to_state_dict
    import torchvision

    torch.manual_seed(1)
    sd = {k: v.detach() for k, v in torchvision.models.resnet18(num_classes=10).state_dict().items()}
    windows = pipe.prepare_state(sd)
    idx = build_index(windows, sd, pipe.tokenizer)
    tokens = torch.randn(len(windows), *windows[0].tokens.shape)
    want = to_state_dict([Window(t, w.mask, w.pos) for t, w in zip(tokens, windows)], sd, pipe.tokenizer)
    flat = tokens.reshape(-1)
    for k, i in idx.items():
        assert torch.equal(flat[i], want[k]), k


@pytest.mark.parametrize("dtype", ["float16", "bfloat16"])
def test_half_decoder_matches_autocast(pipe, dtype):
    """compute_dtype reproduces torch.autocast numerics (weights cast once instead of every call)."""
    dt = getattr(torch, dtype)
    state_dict = _cnn()
    windows = _windows(pipe, state_dict, True)
    model = pipe.model
    ae = model.autoencoder
    pos = torch.stack([w.pos for w in windows]).to(DEVICE)
    sig = {k: torch.stack([w.signals[k] for w in windows]).to(DEVICE) for k in windows[0].signals}
    with torch.no_grad():
        z = torch.stack(model.encode([w.tokens for w in windows], [w.pos for w in windows],
                                     signals=[w.signals for w in windows])).to(DEVICE)
    z_ref = z.clone().requires_grad_()
    with torch.autocast(DEVICE, dtype=dt):
        ref = ae.decoder(z_ref, pos, ae._conditions("decoder", ae._prepare_signals(sig, "decoder", 1)))
    g = torch.randn_like(ref.float())
    (ref.float() * g).sum().backward()
    dec = LatentDecoder(model, windows, state_dict, pipe.tokenizer, DEVICE, compute_dtype=dt)
    z_h = z.clone().requires_grad_()
    out = dec.tokens(z_h)
    assert out.dtype == ref.dtype == dt
    # autocast also runs the position `mix` and the AdaLN heads in half precision; the cached versions here are
    # fp32, so the two differ by a few half-precision ulps
    tol = 2e-2 if dt == torch.bfloat16 else 5e-3
    assert (out.float() - ref.float()).abs().max().item() <= tol * ref.float().abs().max().item()
    (out.float() * g).sum().backward()
    assert (z_h.grad - z_ref.grad).abs().max().item() <= 5 * tol * z_ref.grad.abs().max().item()


def test_compiled_half_decoder_matches_eager(pipe):
    """torch.compile of the half-precision decoder: same tokens and latent gradients as eager, to fp16 rounding."""
    dt = torch.float16
    state_dict = _cnn()
    windows = _windows(pipe, state_dict, True)
    model = pipe.model
    with torch.no_grad():
        z = torch.stack(model.encode([w.tokens for w in windows], [w.pos for w in windows],
                                     signals=[w.signals for w in windows])).to(DEVICE)
    dec = LatentDecoder(model, windows, state_dict, pipe.tokenizer, DEVICE, compute_dtype=dt)
    compiled = torch.compile(dec.tokens, fullgraph=True, dynamic=False)
    za, zb = z.clone().requires_grad_(), z.clone().requires_grad_()
    a, b = dec.tokens(za), compiled(zb)
    assert (a.float() - b.float()).abs().max().item() <= 5e-3 * a.float().abs().max().item()
    g = torch.randn_like(a.float())
    (a.float() * g).sum().backward()
    (b.float() * g).sum().backward()
    assert (za.grad - zb.grad).abs().max().item() <= 2.5e-2 * za.grad.abs().max().item()
