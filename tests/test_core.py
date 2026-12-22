import math

import pytest
import torch

from ditdaam.core import mean_text_attention, reduce_heads, text_attention_maps


def naive_probs(q, k, key_valid=None):
    """Reference: full softmax(q k^T / sqrt(d)) per head, masked keys excluded."""
    logits = q.double() @ k.double().transpose(-1, -2) / math.sqrt(q.shape[-1])
    if key_valid is not None:
        logits = logits.masked_fill(~key_valid, float("-inf"))
    return logits.softmax(-1)


@pytest.fixture
def qk():
    g = torch.Generator().manual_seed(0)
    heads, seq, dim = 6, 23, 16
    q = torch.randn(heads, seq, dim, generator=g)
    k = torch.randn(heads, seq, dim, generator=g)
    return q, k


@pytest.mark.parametrize("head_chunk", [1, 4, 6, 100])
def test_mode_all_matches_full_softmax_columns(qk, head_chunk):
    q, k = qk
    image = slice(7, 23)  # 16 image tokens after 7 text tokens
    select = torch.tensor([1, 2, 5])
    out = text_attention_maps(q, k, image, select, mode="all", head_chunk=head_chunk)
    ref = naive_probs(q, k)[:, 7:23][:, :, select]
    assert out.shape == (6, 16, 3)
    assert out.dtype == torch.float32
    torch.testing.assert_close(out.double(), ref, rtol=1e-5, atol=1e-6)


def test_mode_all_respects_key_mask(qk):
    q, k = qk
    key_valid = torch.ones(23, dtype=torch.bool)
    key_valid[[3, 4]] = False  # padded text keys
    out = text_attention_maps(q, k, slice(7, 23), torch.tensor([0, 6]), key_valid=key_valid, mode="all")
    ref = naive_probs(q, k, key_valid)[:, 7:23][:, :, [0, 6]]
    torch.testing.assert_close(out.double(), ref, rtol=1e-5, atol=1e-6)


def test_mode_text_renormalises_over_valid_text_keys(qk):
    q, k = qk
    text_keys = torch.tensor([0, 1, 2, 5, 6])  # 3 and 4 are padding
    select = torch.tensor([1, 5])
    out = text_attention_maps(q, k, slice(7, 23), select, mode="text", text_keys=text_keys)
    logits = q[:, 7:23].double() @ k[:, text_keys].double().transpose(-1, -2) / math.sqrt(16)
    ref = logits.softmax(-1)[:, :, [1, 3]]
    torch.testing.assert_close(out.double(), ref, rtol=1e-5, atol=1e-6)
    # rows over all valid text keys sum to one in this mode
    full = text_attention_maps(q, k, slice(7, 23), text_keys, mode="text", text_keys=text_keys)
    torch.testing.assert_close(full.sum(-1), torch.ones(6, 16))


def test_mode_text_requires_text_keys(qk):
    q, k = qk
    with pytest.raises(ValueError):
        text_attention_maps(q, k, slice(7, 23), torch.tensor([1]), mode="text")


def test_image_block_before_text_block(qk):
    # MOSS puts the image first: image [0, 16), text [16, 23)
    q, k = qk
    out = text_attention_maps(q, k, slice(0, 16), torch.tensor([16, 22]), mode="all")
    ref = naive_probs(q, k)[:, 0:16][:, :, [16, 22]]
    torch.testing.assert_close(out.double(), ref, rtol=1e-5, atol=1e-6)


def test_bfloat16_inputs_computed_in_float32(qk):
    q, k = qk
    out = text_attention_maps(q.bfloat16(), k.bfloat16(), slice(7, 23), torch.tensor([1]), mode="all")
    ref = naive_probs(q.bfloat16().float(), k.bfloat16().float())[:, 7:23][:, :, [1]]
    torch.testing.assert_close(out.double(), ref, rtol=1e-4, atol=1e-5)


def test_reduce_heads_mean_and_weighted():
    p = torch.arange(2 * 3 * 2, dtype=torch.float32).reshape(2, 3, 2)
    torch.testing.assert_close(reduce_heads(p), p.mean(0))
    w = torch.tensor([[1.0, 0.0, 3.0], [1.0, 2.0, 1.0]])  # [heads, image tokens]
    out = reduce_heads(p, w)
    expected = (p * w[..., None]).sum(0) / w.sum(0)[..., None]
    torch.testing.assert_close(out, expected)
    # a query whose head weights are all zero falls back to zero, not NaN
    out0 = reduce_heads(p, torch.zeros(2, 3))
    assert torch.isfinite(out0).all()



def _naive_mean(q, k, bias=None):
    logits = q.double() @ k.double().transpose(-1, -2) / q.shape[-1] ** 0.5
    if bias is not None:
        logits = logits.masked_fill(~bias, float("-inf")) if bias.dtype == torch.bool else logits + bias.double()
    return logits.softmax(-1).mean(0).float()


def test_mean_text_attention_matches_naive_softmax():
    torch.manual_seed(0)
    q, k = torch.randn(6, 10, 8), torch.randn(6, 5, 8)
    out = mean_text_attention(q, k)
    assert out.shape == (10, 5) and out.dtype == torch.float32
    assert torch.allclose(out, _naive_mean(q, k), atol=1e-6)
    assert torch.allclose(out.sum(-1), torch.ones(10), atol=1e-5)


def test_mean_text_attention_head_chunk_does_not_change_result():
    torch.manual_seed(1)
    q, k = torch.randn(6, 7, 4), torch.randn(6, 3, 4)
    assert torch.allclose(mean_text_attention(q, k, head_chunk=1), mean_text_attention(q, k, head_chunk=8), atol=1e-6)


def test_mean_text_attention_grouped_query_heads():
    torch.manual_seed(2)
    q, k = torch.randn(8, 7, 4), torch.randn(2, 3, 4)
    expected = _naive_mean(q, k.repeat_interleave(4, dim=0))
    assert torch.allclose(mean_text_attention(q, k, head_chunk=3), expected, atol=1e-6)


def test_mean_text_attention_bool_bias_masks_keys():
    torch.manual_seed(3)
    q, k = torch.randn(4, 6, 4), torch.randn(4, 5, 4)
    allowed = torch.tensor([True, True, False, True, False])
    out = mean_text_attention(q, k, bias=allowed)
    assert torch.equal(out[:, ~allowed], torch.zeros(6, 2))
    assert torch.allclose(out.sum(-1), torch.ones(6), atol=1e-5)
    assert torch.allclose(out, _naive_mean(q, k, allowed.expand(4, 6, 5)), atol=1e-6)


def test_mean_text_attention_float_bias_and_scale():
    torch.manual_seed(4)
    q, k = torch.randn(4, 6, 4), torch.randn(4, 5, 4)
    bias = torch.randn(1, 1, 5)
    assert torch.allclose(mean_text_attention(q, k, bias=bias), _naive_mean(q, k, bias.expand(4, 6, 5)), atol=1e-6)
    assert torch.allclose(mean_text_attention(q, k, scale=0.5), mean_text_attention(q * (0.5 * 4**0.5), k), atol=1e-6)


def test_mean_text_attention_half_inputs_give_finite_float32():
    q, k = (torch.randn(4, 6, 4) * 30).half(), (torch.randn(4, 5, 4) * 30).half()
    out = mean_text_attention(q, k)
    assert out.dtype == torch.float32 and bool(torch.isfinite(out).all())


def test_mean_text_attention_image_token_with_no_visible_text_adds_nothing():
    torch.manual_seed(5)
    q, k = torch.randn(4, 3, 4), torch.randn(4, 5, 4)
    allowed = torch.ones(1, 3, 5, dtype=torch.bool)
    allowed[0, 1] = False  # a regional mask that hides every text token from image token 1
    out = mean_text_attention(q, k, bias=allowed)
    assert torch.isfinite(out).all() and torch.equal(out[1], torch.zeros(5))
    assert torch.allclose(out[[0, 2]], _naive_mean(q, k)[[0, 2]], atol=1e-6)
