import numpy as np
import pytest
import torch
from PIL import Image

from ditdaam.evaluate import auroc, grid_labels, mass_in_mask, pointing, score_trace
from ditdaam.trace import Trace


def brute_auroc(scores, labels):
    pos, neg = scores[labels], scores[~labels]
    wins = (pos[:, None] > neg[None, :]).sum() + 0.5 * (pos[:, None] == neg[None, :]).sum()
    return wins / (len(pos) * len(neg))


def test_auroc_matches_pairwise_definition_including_ties():
    rng = np.random.default_rng(0)
    s = rng.integers(0, 5, 200).astype(float)  # many ties
    y = rng.random(200) > 0.6
    assert auroc(torch.tensor(s), torch.tensor(y)) == pytest.approx(brute_auroc(s, y))


def test_auroc_extremes_and_degenerate():
    y = torch.tensor([0, 0, 1, 1], dtype=torch.bool)
    assert auroc(torch.tensor([0.1, 0.2, 0.8, 0.9]), y) == 1.0
    assert auroc(torch.tensor([0.9, 0.8, 0.2, 0.1]), y) == 0.0
    assert np.isnan(auroc(torch.tensor([1.0, 2.0]), torch.tensor([True, True])))


def test_mass_and_pointing():
    m = torch.zeros(4, 4)
    m[0, 0] = 3.0
    m[3, 3] = 1.0
    mask = torch.zeros(4, 4, dtype=torch.bool)
    mask[0, 0] = True
    assert mass_in_mask(m, mask) == pytest.approx(0.75)
    assert pointing(m, mask) == 1.0
    assert pointing(m, ~mask) == 0.0


def test_grid_labels_area_average():
    mask = torch.zeros(8, 8)
    mask[:4, :4] = 1.0
    mask[4:6, 4:8] = 1.0  # covers half of the bottom-right cell
    lab = grid_labels(mask, (2, 2))
    assert lab.tolist() == [[True, False], [False, True]]


def test_score_trace_prefers_the_right_layer():
    maps = torch.rand(2, 3, 2, 16) * 0.01
    maps[:, 1, 0, :4] = 1.0  # layer index 1, token 0 ("dog") hits the dog region exactly
    t = Trace(model="x", prompt="dog hat", image=Image.new("RGB", (8, 8)), token_offsets=[(0, 3), (3, 7)],
              token_strings=["dog", " hat"], token_positions=[0, 1], steps=[0, 1], layers=[0, 5, 9],
              maps=maps, grid=(4, 4), meta={})
    mask = torch.zeros(4, 4, dtype=torch.bool)
    mask[0, :] = True
    res = score_trace(t, {"dog": mask})
    by_layer = {r["layer"]: r["auroc"] for r in res["by_layer"] if r["word"] == "dog"}
    assert by_layer[5] == 1.0 and by_layer[5] > by_layer[0]
    assert {"overall", "by_layer", "by_step", "per_map"} <= set(res)
    assert len(res["per_map"]) == 2 * 3


def test_score_trace_map_word_differs_from_mask_label():
    maps = torch.zeros(1, 1, 2, 16)
    maps[0, 0, 0, :4] = 1.0  # "dog" token lights the top row
    t = Trace(model="x", prompt="dog hat", image=Image.new("RGB", (8, 8)), token_offsets=[(0, 3), (3, 7)],
              token_strings=["dog", " hat"], token_positions=[0, 1], steps=[0], layers=[0],
              maps=maps, grid=(4, 4), meta={})
    top = torch.zeros(4, 4, dtype=torch.bool)
    top[0] = True
    res = score_trace(t, {"dog->top": ("dog", top), "dog->bottom": ("dog", top.flip(0))})
    got = {r["word"]: r["auroc"] for r in res["overall"]}
    assert got["dog->top"] == 1.0 and got["dog->bottom"] < 0.5


def test_parse_score_words():
    from ditdaam.cli import parse_score_words

    assert parse_score_words(["dog", "red:red apple"]) == [("dog", "dog", "dog"), ("red->red apple", "red", "red apple")]
