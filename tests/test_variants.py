import torch
from PIL import Image
from test_krea2_capture import inputs, tiny_model

from ditdaam.capture import AttentionRecorder
from ditdaam.models.krea2 import Krea2Capture
from ditdaam.trace import Trace


def test_one_pass_records_every_variant_like_separate_recorders():
    model = tiny_model()
    inp = inputs()
    multi = AttentionRecorder([0, 2], variants=[("all", "mean"), ("all", "gate"), ("text", "mean")])
    with Krea2Capture(model, multi), torch.no_grad():
        model(**inp)
    for mode, heads in [("all", "mean"), ("all", "gate"), ("text", "mean")]:
        single = AttentionRecorder([0, 2], mode=mode, head_weighting=heads)
        with Krea2Capture(model, single), torch.no_grad():
            model(**inp)
        torch.testing.assert_close(multi.stacked(f"{mode}-{heads}")[2], single.stacked()[2])
    # default variant is the first one
    torch.testing.assert_close(multi.stacked()[2], multi.stacked("all-mean")[2])
    assert multi.variant_names == ["all-mean", "all-gate", "text-mean"]


def test_trace_keeps_variants(tmp_path):
    maps = torch.rand(1, 2, 1, 4)
    other = torch.rand(1, 2, 1, 4)
    t = Trace(model="m", prompt="dog", image=Image.new("RGB", (4, 4)), token_offsets=[(0, 3)],
              token_strings=["dog"], token_positions=[0], steps=[0], layers=[0, 1], maps=maps, grid=(2, 2),
              meta={}, variants={"all-mean": maps, "text-mean": other})
    t.save(tmp_path)
    back = Trace.load(tmp_path)
    assert sorted(back.variants) == ["all-mean", "text-mean"]
    torch.testing.assert_close(back.use("text-mean").maps, other.half().float())
    assert back.use("text-mean").meta["variant"] == "text-mean"


def test_runner_stacks_each_variant_once(monkeypatch):
    from ditdaam.run import _stack_variants

    rec = AttentionRecorder([0], variants=[("text", "mean"), ("all", "mean")])
    calls = []

    def stack(name=None):
        calls.append(name)
        return [0], [1], torch.rand(1, 1, 1, 4)

    monkeypatch.setattr(rec, "stacked", stack)
    steps, layers, maps, variants = _stack_variants(rec)
    assert steps == [0] and layers == [1] and maps is variants["text-mean"]
    assert len(calls) == 2
