import pytest
import torch

from ditdaam.capture import Layout
from ditdaam.core import mean_text_attention
from ditdaam.live import LiveCapture, parse_blocks


def joint(n_text=3, grid=(2, 2), heads=2, dim=4, seed=0, text_first=True):
    """q, k for one sample of a joint sequence and its layout."""
    g = torch.Generator().manual_seed(seed)
    n_image = grid[0] * grid[1]
    q = torch.randn(heads, n_text + n_image, dim, generator=g)
    k = torch.randn(heads, n_text + n_image, dim, generator=g)
    if text_first:
        return q, k, Layout(slice(n_text, n_text + n_image), 0, n_text, grid)
    return q, k, Layout(slice(0, n_image), n_image, n_text, grid)


def expected(q, k, lay):
    return mean_text_attention(q[:, lay.image], k[:, lay.text_keys]).T


def test_parse_blocks():
    assert parse_blocks("1-3, 7") == {1, 2, 3, 7}
    assert parse_blocks("") is None and parse_blocks("all") is None and parse_blocks(None) is None
    with pytest.raises(ValueError):
        parse_blocks("dog")
    with pytest.raises(ValueError):
        parse_blocks("26-23")


def test_observations_are_averaged():
    live = LiveCapture()
    live.begin_run()
    a, b = joint(seed=1), joint(seed=2)
    live.observe(*a, step=0, block=0)
    live.observe(*b, step=0, block=1)
    rec = live.last()
    assert rec.count == 2 and rec.grid == (2, 2) and rec.text_len == 3
    assert torch.allclose(rec.maps(), (expected(*a) + expected(*b)) / 2, atol=1e-6)
    assert rec.maps().shape == (3, 4) and rec.blocks == {0, 1} and rec.steps == {0}


def test_image_first_layout():
    live = LiveCapture()
    live.begin_run()
    q, k, lay = joint(text_first=False, seed=3)
    live.observe(q, k, lay, step=0, block=0)
    assert torch.allclose(live.last().maps(), expected(q, k, lay), atol=1e-6)


def test_step_and_block_filters():
    live = LiveCapture(blocks={1}, every=2)
    assert [s for s in range(5) if live.wants(s, 1)] == [0, 2, 4]
    assert not live.wants(0, 0)
    live.begin_run()
    live.observe(*joint(), step=1, block=1)
    live.observe(*joint(), step=0, block=0)
    assert live.last() is None
    live.observe(*joint(), step=2, block=1)
    assert live.last().count == 1


def test_runs_stay_separate_and_old_ones_are_dropped():
    live = LiveCapture(max_runs=2)
    for grid in ((2, 2), (2, 3), (3, 3)):
        live.begin_run({"grid": grid})
        live.observe(*joint(grid=grid), step=0, block=0)
        live.end_run()
    assert live.last().grid == (3, 3) and live.last(run=-2).grid == (2, 3)
    assert {r.run for r in live.records} == {1, 2}
    assert live.last(run=-3) is None
    assert live.last().meta == {"grid": (3, 3)}


def test_batch_images_are_kept_apart():
    live = LiveCapture()
    live.begin_run()
    a, b = joint(seed=5), joint(seed=6)
    live.observe(*a, step=0, block=0, image=0)
    live.observe(*b, step=0, block=0, image=1)
    assert torch.allclose(live.last(image=1).maps(), expected(*b), atol=1e-6)
    assert torch.allclose(live.last(image=0).maps(), expected(*a), atol=1e-6)


def test_cross_attention_layout():
    """Queries are the image tokens, keys are the text tokens."""
    g = torch.Generator().manual_seed(7)
    q, k = torch.randn(2, 4, 4, generator=g), torch.randn(2, 3, 4, generator=g)
    live = LiveCapture()
    live.begin_run()
    live.observe(q, k, Layout(slice(0, 4), 0, 3, (2, 2)), step=0, block=0)
    assert torch.allclose(live.last().maps(), mean_text_attention(q, k).T, atol=1e-6)


def test_key_bias_reaches_the_maths():
    q, k, lay = joint(seed=8)
    allowed = torch.tensor([True, False, True])
    live = LiveCapture()
    live.begin_run()
    live.observe(q, k, lay, step=0, block=0, bias=allowed)
    assert torch.equal(live.last().maps()[1], torch.zeros(4))


def test_failure_disables_capture_and_is_reported_once():
    live = LiveCapture()
    live.begin_run()
    live.fail(RuntimeError("boom"))
    live.fail(RuntimeError("boom"))
    assert live.active is False and len(live.problems) == 1 and "boom" in live.problems[0]
    live.observe(*joint(), step=0, block=0)
    assert live.last() is None


def test_disabled_capture_wants_nothing():
    live = LiveCapture()
    live.enabled = False
    assert not live.wants(0, 0)


def test_notes_are_deduplicated():
    live = LiveCapture()
    live.note("model X is not supported")
    live.note("model X is not supported")
    assert live.problems == ["model X is not supported"]


def test_a_failed_run_does_not_stop_the_next_one():
    live = LiveCapture()
    live.begin_run()
    live.fail(RuntimeError("boom"))
    assert not live.active and "boom" in live.problems[0]
    live.begin_run()
    assert live.active and live.problems == []
    live.observe(*joint(), step=0, block=0)
    assert live.last().count == 1


def test_switched_off_capture_stays_off():
    live = LiveCapture()
    live.enabled = False
    live.begin_run()
    live.observe(*joint(), step=0, block=0)
    assert not live.active and live.records == []


def test_a_newest_run_without_maps_never_shows_an_older_one():
    live = LiveCapture()
    live.begin_run()
    live.observe(*joint(), step=0, block=0)
    live.begin_run()
    assert live.last() is None and live.last(run=0).count == 1
    assert live.for_picture((32, 32)) is None


def test_for_picture_finds_the_run_that_made_a_picture_of_that_size():
    live = LiveCapture()
    for grid in ((4, 4), (6, 6)):  # a first pass, then a hires pass on the same captured model
        live.begin_run()
        live.observe(*joint(grid=grid), step=0, block=0)
    assert live.for_picture((64, 64)).grid == (4, 4)
    assert live.for_picture((96, 96)).grid == (6, 6)
    assert live.for_picture((100, 37)) is None


def test_failure_discards_only_the_incomplete_pass():
    live = LiveCapture()
    for step in range(2):
        live.begin_run()
        live.observe(*joint(), step=step, block=0)
    live.fail(RuntimeError("interrupted"))
    assert live.last() is None
    assert live.for_picture((32, 32)) is None
    assert live.last(run=0).count == 1


def test_double_size_pass_does_not_match_original():
    live = LiveCapture()
    for grid in [(4, 6), (8, 12)]:
        live.begin_run()
        live.observe(*joint(grid=grid), step=0, block=0)
    assert live.for_picture((96, 64)).run == 0
    assert live.for_picture((192, 128)).run == 1
    assert live.for_picture((48, 32)) is None
