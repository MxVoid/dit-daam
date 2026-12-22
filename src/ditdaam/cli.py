from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

MODELS = {
    # name: (family, default steps, default guidance)
    "krea2-turbo": ("krea2", 8, 0.0),
    "krea2-raw": ("krea2", 52, 3.5),
    "moss-base": ("moss", 28, 3.0),
    "moss-sft": ("moss", 28, 3.0),
}


def parse_ranges(text: str | None) -> list[int] | None:
    """``"0-3,7,10-11"`` -> ``[0, 1, 2, 3, 7, 10, 11]``; ``None``/``"all"`` -> ``None``."""
    if text is None or text.strip().lower() == "all":
        return None
    if len(text) > 65536:
        raise argparse.ArgumentTypeError("selection is too long")
    out: list[int] = []
    for part in text.split(","):
        part = part.strip()
        match = re.fullmatch(r"([0-9]+)(?:\s*-\s*([0-9]+))?", part)
        if not match:
            raise argparse.ArgumentTypeError("expected indices like 1-5,23-26 or all")
        lo, hi = int(match[1]), int(match[2] or match[1])
        if hi < lo:
            raise argparse.ArgumentTypeError(f"range {part!r} runs backwards")
        if hi >= 65536 or len(out) + hi - lo + 1 > 65536:
            raise argparse.ArgumentTypeError("choose at most 65536 indices from 0 to 65535")
        out.extend(range(lo, hi + 1))
    return sorted(set(out))


def parse_lora_arg(text: str) -> tuple[str, float]:
    """``PATH:STRENGTH`` -> ``(PATH, STRENGTH)``; a Windows drive colon stays in the path; no strength = 1.0."""
    m = re.match(r"^(.*):([-+]?[0-9]*\.?[0-9]+)$", text)
    return (m.group(1), float(m.group(2))) if m else (text, 1.0)


def parse_size(text: str) -> tuple[int, int]:
    w, h = text.lower().split("x")
    return int(w), int(h)


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="dit-daam", description=__doc__)
    sub = p.add_subparsers(dest="cmd", required=True)

    r = sub.add_parser("run", help="generate an image and per-word attention heatmaps")
    r.add_argument("--model", choices=sorted(MODELS), default="krea2-turbo")
    r.add_argument("--weights", required=True, help="local diffusers folder of the model")
    r.add_argument("--prompt", required=True)
    r.add_argument("--words", nargs="*", help="words/phrases to map (default: content words of the prompt)")
    r.add_argument("--out", required=True, help="output folder")
    r.add_argument("--seed", type=int, default=0)
    r.add_argument("--size", type=parse_size, help="WIDTHxHEIGHT, multiples of 16 (default 1024x1024)")
    r.add_argument("--steps", type=int, help="sampling steps (default per model)")
    r.add_argument("--guidance", type=float, help="guidance scale (default per model)")
    r.add_argument("--negative", default="", help="negative prompt (CFG models)")
    r.add_argument("--transformer-file", help="Krea 2: ComfyUI single-file transformer (fp8_scaled or bf16) instead of "
                   "the --weights transformer; --weights still gives text encoder, tokenizer and VAE")
    r.add_argument("--lora", action="append", type=parse_lora_arg, metavar="PATH:STRENGTH",
                   help="Krea 2 with --transformer-file: LoRA merged in order (repeat; replaces a recipe's chain)")
    r.add_argument("--recipe", help="JSON file with transformer file, LoRAs, size, steps, guidance and sampler "
                   "(see ditdaam/recipes.py); flags given here win")
    r.add_argument("--sampler", choices=["pipeline", "er_sde"],
                   help="pipeline: diffusers' own; er_sde: ComfyUI er_sde + simple schedule, shift 1.15")
    r.add_argument("--comfy-models", help="ComfyUI models folder that relative recipe paths are read against "
                   "(default: the recipe file's folder)")
    r.add_argument("--mode", choices=["all", "text"], default="all",
                   help="all: model's own attention probability; text: renormalised over text keys")
    r.add_argument("--heads", choices=["mean", "gate"], default="mean",
                   help="head reduction; gate = weight heads by Krea 2's sigmoid output gate")
    r.add_argument("--variants", help="capture several map variants on the same image, e.g. "
                   "all-mean,all-gate,text-mean (first one is the default for rendering)")
    r.add_argument("--capture-layers", type=parse_ranges, help="blocks to capture, e.g. 0-27 (default all)")
    r.add_argument("--capture-steps", type=parse_ranges, help="steps to capture, e.g. 0-7 (default all)")
    r.add_argument("--int8", dest="int8", action="store_true", default=None, help="int8 weight-only transformer blocks")
    r.add_argument("--no-int8", dest="int8", action="store_false")
    r.add_argument("--device", default="cuda")
    r.add_argument("--dtype", choices=["auto", "bf16", "fp16", "fp32"], default="auto",
                   help="maths dtype; auto = fp32 maths with bf16/int8 weights on RDNA1/2 AMD GPUs, else bf16 "
                        "(fp16 overflows in Krea 2)")
    r.add_argument("--offload-blocks", type=int, default=0,
                   help="keep the last N transformer blocks in CPU RAM, copied to the GPU only while they run")
    r.add_argument("--head-chunk", type=int, default=8, help="heads per matmul when rebuilding maps")
    r.add_argument("--attn-chunk", type=int, default=1024,
                   help="query chunk for the attention kernel (bounds memory with math-only SDPA); 0 = off")
    _render_args(r)

    v = sub.add_parser("render", help="re-render a saved trace (no GPU needed)")
    v.add_argument("trace", help="folder written by `run`")
    v.add_argument("--words", nargs="*")
    v.add_argument("--out", help="output folder (default: <trace>/overlays)")
    _render_args(v)

    t = sub.add_parser("tokens", help="list the prompt tokens stored in a trace")
    t.add_argument("trace")

    m = sub.add_parser("maps", help="draw any words from a saved maps file (.ditdaam.npz), no GPU needed")
    m.add_argument("file")
    m.add_argument("--words", nargs="*", help="words or phrases (default: first words of the prompt)")
    m.add_argument("--max-words", type=int, default=8)
    m.add_argument("--smooth", type=float, default=1.0, help="Gaussian sigma in token-grid cells")
    m.add_argument("--opacity", type=float, default=0.6)
    m.add_argument("--out", help="output folder (default: next to the file)")
    m.add_argument("--tokens", action="store_true", help="list the prompt tokens instead of drawing")
    m.add_argument("--at", metavar="X,Y",
                   help="rank the words the picture read at this pixel; writes <name>_at_X_Y.png with the top ones")
    m.add_argument("--top", type=_positive_int, default=6, help="with --at: heatmaps of this many top words")

    s = sub.add_parser("score", help="score a trace's maps against CLIPSeg masks of its image")
    s.add_argument("trace")
    s.add_argument("--words", nargs="*")
    s.add_argument("--threshold", type=float, default=0.5, help="CLIPSeg probability threshold")
    s.add_argument("--device", default="cpu")
    s.add_argument("--variant", help="score one variant (default: all captured variants)")
    s.add_argument("--smooth", type=float, default=0.0, help="Gaussian sigma in token-grid cells")
    return p


def _positive_int(text: str) -> int:
    value = int(text)
    if value < 1:
        raise argparse.ArgumentTypeError(f"must be 1 or more, got {value}")
    return value


def _render_args(p: argparse.ArgumentParser) -> None:
    p.add_argument("--layers", type=parse_ranges, help="blocks to average for the main maps, e.g. 8-20 (default all captured)")
    p.add_argument("--use-steps", type=parse_ranges, help="steps to average for the main maps, e.g. 2-7 (default all captured)")
    p.add_argument("--clip", type=float, default=None, help="percentile cap before normalising, e.g. 99.5")
    p.add_argument("--no-sweeps", action="store_true", help="skip the per-block and per-step sheets")
    p.add_argument("--variant", help="which captured variant to render (default: the first)")
    p.add_argument("--smooth", type=float, default=0.0, help="Gaussian sigma in token-grid cells (e.g. 1.0)")


def _check_selection(flag, requested, available):
    for index in requested or ():
        if index not in available:
            raise SystemExit(f"{flag}: index {index} is outside the available selection")


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    from .render import render
    from .trace import Trace

    if args.cmd == "tokens":
        tr = Trace.load(args.trace)
        for i, pos in enumerate(tr.token_positions):
            print(f"{i:3d}  pos {pos:4d}  {tr.token_strings[pos]!r:20s} {tr.token_offsets[pos]}")
        return 0

    if args.cmd == "score":
        return _score(args)

    if args.cmd == "maps":
        return _maps(args)

    if args.cmd == "render":
        tr = Trace.load(args.trace)
        _check_selection("--layers", args.layers, tr.layers)
        _check_selection("--use-steps", args.use_steps, tr.steps)
        out = Path(args.out) if args.out else Path(args.trace) / "overlays"
    else:
        family, kw = run_kwargs(args)
        blocks = range(28 if family == "krea2" else 42)
        steps = range(kw["num_steps"])
        _check_selection("--capture-layers", args.capture_layers, blocks)
        _check_selection("--capture-steps", args.capture_steps, steps)
        _check_selection("--layers", args.layers, args.capture_layers or blocks)
        _check_selection("--use-steps", args.use_steps, args.capture_steps or steps)
        if family == "krea2":
            from .run import run_krea2

            tr = run_krea2(args.weights, args.prompt, int8=True if args.int8 is None else args.int8,
                           head_weighting=args.heads, **kw)
        else:
            from .run import run_moss

            if args.heads != "mean":
                print("MOSS-Image has no per-head output gate; using --heads mean", file=sys.stderr)
            if kw.pop("transformer_file") or kw.pop("loras") or kw.pop("sampler") != "pipeline":
                raise SystemExit("--transformer-file, --lora and --sampler are Krea 2 only")
            tr = run_moss(args.weights, args.prompt, int8=bool(args.int8), **kw)
        tr.save(args.out)
        out = Path(args.out) / "overlays"
        print(json.dumps({k: v for k, v in tr.meta.items() if k != "sigmas"}))

    if args.variant:
        tr = tr.use(args.variant)
    written = render(
        tr, args.words, out,
        steps=args.use_steps, layers=args.layers,
        clip=args.clip, sweeps=not args.no_sweeps, smooth=args.smooth,
    )
    print(f"wrote {len(written)} files to {out}")
    return 0


def _maps(args) -> int:
    from .align import word_positions
    from .mapfile import SUFFIX, load_maps
    from .render import output_names
    from .sheet import draw_matches, pick_words

    if args.at is not None and (args.words or args.tokens):
        raise SystemExit("--at ranks every word of the prompt: leave out --words and --tokens")
    saved = load_maps(args.file)
    if args.tokens:
        print(f"{len(saved.offsets)} tokens, grid {saved.grid[0]}x{saved.grid[1]}")
        for i, span in enumerate(saved.offsets):
            print(f"{i:4d}  {'-' if span is None else repr(saved.prompt[span[0]:span[1]])[1:-1] or '-'}")
        return 0
    path = Path(args.file)
    out = Path(args.out) if args.out else path.parent
    out.mkdir(parents=True, exist_ok=True)
    stem = (path.name[: -len(SUFFIX)] if path.name.endswith(SUFFIX) else path.stem).rstrip("_") or "maps"
    if args.at is not None:
        return _maps_at(saved, args.at, args.smooth, args.top, args.opacity, out, stem)
    if saved.image is None:
        raise ValueError("this file holds no picture: pass the one it was made from")
    found, missing = word_positions(saved.prompt, saved.offsets, pick_words(saved.prompt, args.words, args.max_words))
    sheet, overlays, _ = draw_matches(saved.image, saved.maps, saved.grid, found, missing, args.smooth, args.opacity)
    names = output_names(found)
    for word, ov in zip(found, overlays, strict=True):
        ov.save(out / f"{stem}_{names[word]}.png")
    sheet.save(out / f"{stem}_sheet.png")
    if missing:
        print(f"not in the prompt: {', '.join(missing)}", file=sys.stderr)
    print(f"wrote {len(overlays) + 1} files to {out}")
    return 0


def _maps_at(saved, at: str, smooth: float, top: int, opacity: float, out: Path, stem: str) -> int:
    from .sheet import word_maps
    from .spot import (
        cell_at,
        prompt_words,
        ranked_text,
        spot_pixel,
        spot_sheet,
        words_at,
    )

    if saved.image is None:
        raise SystemExit("this maps file holds no picture, so pixels cannot be placed")
    w, h = saved.image.size
    try:
        x, y = spot_pixel(*(float(v) for v in at.split(",")), (w, h))
    except (TypeError, ValueError):
        raise SystemExit(f"--at wants X,Y in pixels inside the {w}x{h} picture, got {at!r}") from None
    grids = word_maps(saved.maps, saved.grid, prompt_words(saved.prompt, saved.offsets), smooth)
    row, col = cell_at(x, y, (w, h), saved.grid)
    print(f"pixel {x},{y} = grid row {row}, col {col}")
    ranked = words_at(grids, (row, col))
    print(ranked_text(ranked))
    sheet, _ = spot_sheet(saved.image, grids, (x, y), top=top, alpha=opacity, ranked=ranked)
    dest = out / f"{stem}_at_{x}_{y}.png"
    sheet.save(dest)
    print(f"wrote {dest}")
    return 0


def run_kwargs(args) -> tuple[str, dict]:
    """Model family and the keyword arguments for ``run_krea2``/``run_moss``: model defaults, then the model's
    recipe file (if any), then explicit flags."""
    import os

    from .recipes import load_recipe, resolve_path

    family, steps, guidance = MODELS[args.model]
    recipe = load_recipe(args.recipe) if args.recipe else {}
    root = args.comfy_models or (os.path.dirname(os.path.abspath(args.recipe)) if args.recipe else "")
    in_comfy = lambda rel: resolve_path(rel, root)
    width, height = args.size or recipe.get("size", (1024, 1024))
    transformer_file = args.transformer_file or (in_comfy(recipe["transformer_file"]) if "transformer_file" in recipe else None)
    loras = args.lora if args.lora is not None else [(in_comfy(p), s) for p, s in recipe.get("loras", [])]
    return family, {
        "model_name": args.model, "height": height, "width": width,
        "num_steps": args.steps or recipe.get("steps") or steps,
        "guidance": recipe.get("guidance", guidance) if args.guidance is None else args.guidance,
        "negative_prompt": args.negative, "seed": args.seed, "device": args.device, "mode": args.mode,
        "head_chunk": args.head_chunk, "attn_chunk": args.attn_chunk or None, "offload_blocks": args.offload_blocks,
        "dtype_name": args.dtype,
        "variants": [tuple(v.split("-", 1)) for v in args.variants.split(",")] if args.variants else None,
        "capture_layers": set(args.capture_layers) if args.capture_layers else None,
        "capture_steps": set(args.capture_steps) if args.capture_steps else None,
        "transformer_file": transformer_file,
        "loras": loras,
        "sampler": args.sampler or recipe.get("sampler", "pipeline"),
    }


def parse_score_words(words: list[str]) -> list[tuple[str, str, str]]:
    """``["dog", "red:red apple"]`` -> ``[(label, map_word, mask_text), ...]``: score the map of ``map_word``
    against the CLIPSeg mask of ``mask_text``."""
    out = []
    for w in words:
        if ":" in w:
            mw, mt = (x.strip() for x in w.split(":", 1))
            out.append((f"{mw}->{mt}", mw, mt))
        else:
            out.append((w, w, w))
    return out


def _score(args) -> int:

    from .evaluate import best_layers, clipseg_masks, grid_labels, score_trace
    from .heatmap import overlay
    from .render import default_words, output_names
    from .trace import Trace

    tr = Trace.load(args.trace)
    items = parse_score_words(args.words or default_words(tr.prompt))
    out = Path(args.trace) / "score"
    if out.resolve().parent != Path(args.trace).resolve() or out.is_symlink():
        raise ValueError("score output must be inside the trace folder")
    out.mkdir(parents=True, exist_ok=True)

    def destination(filename):
        path = out / filename
        if path.is_symlink() or path.resolve().parent != out.resolve():
            raise ValueError("invalid score output path")
        return path

    texts = sorted({mt for _, _, mt in items})
    full = clipseg_masks(tr.image, texts, threshold=args.threshold, device=args.device)
    grid = {t: grid_labels(m, tr.grid) for t, m in full.items()}
    mask_names = output_names(full)
    for t, m in full.items():
        overlay(tr.image, m.float(), alpha=0.5).save(destination(f"mask_{mask_names[t]}.png"))
    masks = {lab: (mw, grid[mt]) for lab, mw, mt in items}
    names = [args.variant] if args.variant else (sorted(tr.variants) or [None])
    summary = {}
    for name in names:
        t = tr.use(name) if name else tr
        res = score_trace(t, masks, smooth=args.smooth)
        res["best_layers"] = best_layers(res, k=8)
        tag = (name or "default") + (f"_smooth{args.smooth:g}" if args.smooth else "")
        destination(f"score_{tag}.json").write_text(json.dumps(res, indent=1))
        summary[tag] = {r["word"]: r for r in res["overall"]}
        print(f"== {tag}")
        for r in res["overall"]:
            print(f"{r['word']:>12s}  auroc {r['auroc']:.3f}  mass {r['mass']:.2f} (area {r['area']:.2f})  point {r['point']:.0f}")
        print("   best blocks (mean auroc over words):", ", ".join(f"{l}:{v:.3f}" for l, v in res["best_layers"]))
    destination("summary.json").write_text(json.dumps(summary, indent=1))
    print(f"wrote {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
