import numpy as np
import pytest
import torch
from PIL import Image

from ditdaam.heatmap import aggregate, colorize, normalize, overlay, sheet, upsample


def test_aggregate_sums_word_tokens_and_averages_steps_layers():
    maps = torch.zeros(2, 3, 4, 6)  # [steps, layers, tokens, image]
    maps[:, :, 1] = 1.0
    maps[:, :, 2] = 2.0
    maps[1, 2, 2] = 8.0
    out = aggregate(maps, (2, 3), {"dog": [1, 2], "hat": [3]})
    assert set(out) == {"dog", "hat"}
    assert out["dog"].shape == (2, 3)
    expected = 1.0 + (2.0 * 5 + 8.0) / 6
    torch.testing.assert_close(out["dog"], torch.full((2, 3), expected))
    sub = aggregate(maps, (2, 3), {"dog": [2]}, steps=[1], layers=[2])
    torch.testing.assert_close(sub["dog"], torch.full((2, 3), 8.0))


def test_aggregate_keeps_row_major_grid():
    maps = torch.arange(6, dtype=torch.float32).reshape(1, 1, 1, 6)
    out = aggregate(maps, (2, 3), {"w": [0]})["w"]
    assert out.tolist() == [[0, 1, 2], [3, 4, 5]]


def test_upsample_and_normalize():
    m = torch.tensor([[0.0, 1.0], [2.0, 3.0]])
    up = upsample(m, (8, 8))
    assert up.shape == (8, 8) and up.min() >= 0
    n = normalize(up)
    assert float(n.min()) == 0.0 and float(n.max()) == pytest.approx(1.0)
    flat = normalize(torch.ones(4, 4))
    assert torch.isfinite(flat).all() and float(flat.max()) == 0.0
    spike = torch.zeros(10, 10)
    spike[0, 0] = 100.0
    spike[5:, 5:] = 1.0
    clipped = normalize(spike, clip_percentile=95)
    assert float(clipped[7, 7]) == pytest.approx(1.0)


def test_colorize_and_overlay_shapes():
    m = torch.linspace(0, 1, 64).reshape(8, 8)
    rgb = colorize(m)
    assert rgb.shape == (8, 8, 3) and rgb.dtype == np.uint8
    assert tuple(rgb[0, 0]) != tuple(rgb[-1, -1])
    img = Image.new("RGB", (32, 16), (128, 128, 128))
    out = overlay(img, torch.rand(2, 4))
    assert out.size == (32, 16) and out.mode == "RGB"


def test_sheet_lays_out_labelled_panels():
    img = Image.new("RGB", (40, 30), (200, 10, 10))
    out = sheet([("image", img), ("dog", img), ("hat", img)], cols=2)
    assert out.size[0] >= 80 and out.size[1] >= 60


def test_blur_keeps_mass_and_damps_checkerboard():
    from ditdaam.heatmap import blur

    checker = (torch.arange(16)[:, None] + torch.arange(16)[None, :]) % 2 * 1.0
    out = blur(checker, sigma=1.0)
    assert out.shape == checker.shape
    torch.testing.assert_close(out.sum(), checker.sum(), rtol=1e-4, atol=1e-4)
    assert out[4:12, 4:12].std() < 0.1 * checker.std()
    assert torch.equal(blur(checker, sigma=0), checker)


def test_aggregate_with_smoothing():
    maps = torch.zeros(1, 1, 1, 64)
    maps[0, 0, 0, 27] = 1.0
    out = aggregate(maps, (8, 8), {"w": [0]}, smooth=1.0)["w"]
    assert out[3, 3] < 1.0 and out[3, 4] > 0


def test_blur_on_a_grid_smaller_than_the_kernel():
    """A 2x2 grid with sigma 1 (kernel radius 3) must not fail; mass stays the same."""
    from ditdaam.heatmap import blur

    m = torch.tensor([[1.0, 0.0], [0.0, 0.0]])
    out = blur(m, 1.0)
    assert out.shape == (2, 2) and abs(float(out.sum()) - 1.0) < 1e-5 and float(out[0, 0]) > float(out[1, 1])
    assert torch.equal(blur(torch.ones(1, 1), 1.0), torch.ones(1, 1))
