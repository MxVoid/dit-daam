"""Free the encoder before loading the transformer and release the transformer before decoding."""

from __future__ import annotations

import gc
import time
from pathlib import Path

import torch

from .capture import AttentionRecorder
from .offload import BlockOffloader
from .trace import Trace


def _placement(prefix: str, offloaded: list[int], device: str):
    heads = tuple(f"{prefix}.{i}." for i in offloaded)
    return lambda key: "cpu" if heads and key.startswith(heads) else device


def _free(device) -> None:
    gc.collect()
    if str(device).startswith("cuda") and torch.cuda.is_available():
        torch.cuda.empty_cache()


DTYPES = {"bf16": torch.bfloat16, "fp16": torch.float16, "fp32": torch.float32}


def compute_dtype(name: str, device: str) -> torch.dtype:
    """RDNA 1 and 2 lack fast bf16 matrix operations. Krea 2 can overflow in fp16."""
    if name != "auto":
        return DTYPES[name]
    return torch.float32 if _slow_bf16(device) else torch.bfloat16


def _slow_bf16(device: str) -> bool:
    if not (str(device).startswith("cuda") and torch.cuda.is_available()):
        return False
    arch = getattr(torch.cuda.get_device_properties(torch.device(device)), "gcnArchName", "")
    return arch.startswith(("gfx101", "gfx103"))


def _log(msg: str, t0: float, device) -> None:
    mem = ""
    if str(device).startswith("cuda") and torch.cuda.is_available():
        mem = f" | gpu alloc {torch.cuda.memory_allocated() / 2**30:.1f} GiB, peak {torch.cuda.max_memory_allocated() / 2**30:.1f} GiB"
    print(f"[{time.time() - t0:7.1f}s] {msg}{mem}", flush=True)


def _recorder(token_positions, capture_layers, capture_steps, mode, head_weighting, head_chunk, variants=None):
    return AttentionRecorder(
        token_positions,
        layers=capture_layers,
        steps=capture_steps,
        mode=mode,
        head_weighting=head_weighting,
        head_chunk=head_chunk,
        variants=variants,
    )


def _stack_variants(rec: AttentionRecorder):
    first, *rest = rec.variant_names
    steps, layers, maps = rec.stacked(first)
    variants = {first: maps}
    for name in rest:
        variants[name] = rec.stacked(name)[2]
    return steps, layers, maps, variants


def _quantize_moss(name, module):
    # MOSS reads proj["q"].weight.dtype to cast inputs to all the block's projections.
    return name.startswith("layers.") and not name.endswith(".proj.q")


def run_krea2(
    weights: str | Path,
    prompt: str,
    *,
    model_name: str = "krea2-turbo",
    height: int = 1024,
    width: int = 1024,
    num_steps: int = 8,
    guidance: float = 0.0,
    negative_prompt: str = "",
    seed: int = 0,
    device: str = "cuda",
    int8: bool = True,
    mode: str = "all",
    head_weighting: str = "mean",
    head_chunk: int = 8,
    capture_layers: set[int] | None = None,
    capture_steps: set[int] | None = None,
    max_sequence_length: int = 512,
    attn_chunk: int | None = 1024,
    variants: list[tuple[str, str]] | None = None,
    offload_blocks: int = 0,
    dtype_name: str = "auto",
    transformer_file: str | Path | None = None,
    loras: list[tuple[str, float]] | None = None,
    sampler: str = "pipeline",
) -> Trace:
    """``transformer_file``: a ComfyUI single-file transformer (e.g. ``krea2_raw_fp8_scaled``) used instead of
    ``weights/transformer``, with ``loras`` ``(path, strength)`` merged in order. ``sampler="er_sde"``: ComfyUI's
    er_sde + simple schedule (shift 1.15) instead of the pipeline's Euler with size-based shift."""
    from diffusers import AutoencoderKLQwenImage, Krea2Pipeline, Krea2Transformer2DModel
    from transformers import AutoTokenizer, Qwen3VLModel

    from .models.krea2 import (
        KREA2_PREFIX,
        KREA2_START_IDX,
        Krea2Capture,
        compact_text,
        krea2_prompt_offsets,
    )
    from .quant import cast_linears, load_streaming

    weights = Path(weights)
    t0 = time.time()
    dtype = compute_dtype(dtype_name, device)  # activations and maths
    storage = torch.bfloat16 if dtype == torch.float32 else dtype  # non-int8 weights

    tokenizer = AutoTokenizer.from_pretrained(weights / "tokenizer")
    text_encoder = Qwen3VLModel.from_pretrained(weights / "text_encoder", dtype=torch.bfloat16, device_map=device).eval()
    pipe = Krea2Pipeline.from_pretrained(
        weights, transformer=None, vae=None, text_encoder=text_encoder, tokenizer=tokenizer
    )
    if pipe.prompt_template_encode_prefix != KREA2_PREFIX or pipe.prompt_template_encode_start_idx != KREA2_START_IDX:
        raise RuntimeError("installed Krea2Pipeline uses a different text template than ditdaam expects")
    _log("text encoder loaded", t0, device)
    with torch.no_grad():
        embeds, mask = pipe.encode_prompt(prompt, device=device, max_sequence_length=max_sequence_length)
        neg = neg_mask = None
        if guidance > 0:
            neg, neg_mask = pipe.encode_prompt(negative_prompt, device=device, max_sequence_length=max_sequence_length)
    offsets = krea2_prompt_offsets(tokenizer, prompt, max_sequence_length)
    ids = tokenizer(
        KREA2_PREFIX + prompt, truncation=True, padding="max_length",
        max_length=max_sequence_length + KREA2_START_IDX - 5,
    ).input_ids[KREA2_START_IDX:] + tokenizer("<|im_end|>\n<|im_start|>assistant\n").input_ids
    token_strings = [tokenizer.decode([i]) for i in ids]
    del text_encoder
    pipe.text_encoder = None
    _free(device)
    _log("prompt encoded, text encoder freed", t0, device)

    embeds_c, kept = compact_text(embeds.to(dtype), mask)
    n_prompt = sum(o is not None for o in offsets)
    if kept[:n_prompt].tolist() != list(range(n_prompt)):
        raise RuntimeError("prompt tokens are not the first valid text tokens")
    neg_c = None
    if neg is not None:
        neg_c, _ = compact_text(neg.to(dtype), neg_mask)
    del embeds, neg
    token_offsets = [offsets[p] for p in kept.tolist()]
    token_strings = [token_strings[p] for p in kept.tolist()]

    quantize = (lambda name, module: name.startswith("transformer_blocks.")) if int8 else None
    n_layers = Krea2Transformer2DModel.load_config(weights / "transformer")["num_layers"]
    off_idx = list(range(n_layers - offload_blocks, n_layers)) if offload_blocks else []
    if loras and not transformer_file:
        raise ValueError("loras need transformer_file (they are merged into the ComfyUI single file)")
    source = None
    if transformer_file:
        from .lora import LoraChain, LoraFile
        from .models.krea2_raw import raw_fp8_module_names, raw_fp8_tensors

        names = raw_fp8_module_names(transformer_file)
        chain = LoraChain([LoraFile(p, s, names) for p, s in (loras or [])])
        for f in chain.files:
            note = f", not in the model (skipped, as ComfyUI does): {f.unmatched}" if f.unmatched else ""
            print(f"lora {Path(f.name).name} x{f.strength}: {len(f.modules)} modules{note}", flush=True)
        source = raw_fp8_tensors(transformer_file, chain, work_device=device)
    transformer = load_streaming(
        Krea2Transformer2DModel, weights / "transformer", device=device, dtype=storage, quantize=quantize,
        placement=_placement("transformer_blocks", off_idx, device), source=source,
    )
    if storage != dtype:
        cast_linears(transformer, lambda name, m: True, dtype)
    pipe.transformer = transformer
    if sampler == "er_sde":
        from .comfy_sampling import install_er_sde

        install_er_sde(pipe, num_steps, height, width, seed, device)
    elif sampler != "pipeline":
        raise ValueError(f"unknown sampler {sampler!r}")
    _log(f"transformer loaded ({'int8 blocks' if int8 else 'bf16'}, {len(off_idx)} blocks in CPU RAM)", t0, device)
    rec = _recorder(list(range(n_prompt)), capture_layers, capture_steps, mode, head_weighting, head_chunk, variants)
    call = {
        "prompt_embeds": embeds_c,
        "prompt_embeds_mask": torch.ones(embeds_c.shape[:2], dtype=torch.bool, device=device),
        "guidance_scale": guidance,
        "num_inference_steps": num_steps,
        "height": height,
        "width": width,
        "generator": torch.Generator("cpu").manual_seed(seed),
        "output_type": "latent",
    }
    if neg_c is not None:
        call["negative_prompt_embeds"] = neg_c
        call["negative_prompt_embeds_mask"] = torch.ones(neg_c.shape[:2], dtype=torch.bool, device=device)
    offloader = BlockOffloader([transformer.transformer_blocks[i] for i in off_idx], device)
    with offloader, Krea2Capture(transformer, rec, cond_embeds=embeds_c, attn_chunk=attn_chunk), torch.no_grad():
        latents = pipe(**call).images
    sigmas = [float(s) for s in pipe.scheduler.sigmas[:num_steps]]
    pipe.transformer = None
    del transformer
    _free(device)
    _log("sampling done, transformer freed", t0, device)

    vae = AutoencoderKLQwenImage.from_pretrained(weights / "vae", torch_dtype=torch.bfloat16).to(device).eval()
    with torch.no_grad():
        lat = pipe._unpack_latents(latents, height, width).to(vae.dtype)
        mean = torch.tensor(vae.config.latents_mean).view(1, vae.config.z_dim, 1, 1, 1).to(lat)
        std = 1.0 / torch.tensor(vae.config.latents_std).view(1, vae.config.z_dim, 1, 1, 1).to(lat)
        image = vae.decode(lat / std + mean, return_dict=False)[0][:, :, 0]
        image = pipe.image_processor.postprocess(image, output_type="pil")[0]
    del vae
    _free(device)
    _log("decoded", t0, device)

    steps, layers, maps, captured = _stack_variants(rec)
    return Trace(
        model=model_name,
        prompt=prompt,
        image=image,
        token_offsets=token_offsets,
        token_strings=token_strings,
        token_positions=list(range(n_prompt)),
        steps=steps,
        layers=layers,
        maps=maps,
        grid=rec.grid,
        variants=captured,
        meta={
            "variant": rec.variant_names[0],
            "seed": seed, "height": height, "width": width, "num_steps": num_steps, "guidance": guidance,
            "negative_prompt": negative_prompt if guidance > 0 else None, "int8": int8, "mode": mode,
            "head_weighting": head_weighting, "attn_chunk": attn_chunk, "offload_blocks": offload_blocks,
            "dtype": f"{str(storage).replace('torch.', '')} weights, {str(dtype).replace('torch.', '')} maths",
            "sigmas": sigmas, "seconds": round(time.time() - t0, 1), "sampler": sampler,
            "transformer_file": str(transformer_file) if transformer_file else None,
            "loras": [[str(p), s] for p, s in (loras or [])],
        },
    )


def run_moss(
    weights: str | Path,
    prompt: str,
    *,
    model_name: str = "moss-base",
    height: int = 1024,
    width: int = 1024,
    num_steps: int = 28,
    guidance: float = 3.0,
    negative_prompt: str = "",
    uncond_skip_layers: tuple[int, ...] = (22,),
    seed: int = 0,
    device: str = "cuda",
    int8: bool = False,
    text_encoder_gpu_gib: float = 8.0,
    mode: str = "all",
    head_chunk: int = 8,
    capture_layers: set[int] | None = None,
    capture_steps: set[int] | None = None,
    max_sequence_length: int = 4096,
    attn_chunk: int | None = 1024,
    variants: list[tuple[str, str]] | None = None,
    offload_blocks: int = 0,
    text_encoder_cpu_gib: float = 10.0,
    dtype_name: str = "auto",
) -> Trace:
    from diffusers import AutoencoderKLFlux2
    from diffusers.image_processor import VaeImageProcessor
    from transformers import AutoModel, AutoTokenizer

    from .models.moss import MossCapture, load_moss_module, moss_prompt_offsets
    from .quant import cast_linears, load_streaming

    weights = Path(weights)
    t0 = time.time()
    maths = compute_dtype(dtype_name, device)
    # MOSS infers activation dtype from storage. Cast only the matrix operations.
    dtype = torch.bfloat16 if maths == torch.float32 else maths
    mod = load_moss_module(weights / "pipeline_moss_image.py")

    tokenizer = AutoTokenizer.from_pretrained(weights / "tokenizer")
    gpu_index = torch.device(device).index or 0
    offload_dir = weights.parent / f"{weights.name}-te-offload"
    text_encoder = AutoModel.from_pretrained(
        weights / "text_encoder", dtype=torch.bfloat16, device_map="auto",
        max_memory={gpu_index: f"{text_encoder_gpu_gib}GiB", "cpu": f"{text_encoder_cpu_gib}GiB"},
        offload_folder=str(offload_dir),
    ).eval()
    _log("text encoder loaded", t0, device)

    def encode(text: str):
        formatted = tokenizer.apply_chat_template(
            [{"role": "user", "content": text}], tokenize=False, add_generation_prompt=True, enable_thinking=True
        )
        inputs = tokenizer(formatted, return_tensors="pt", truncation=True, max_length=max_sequence_length)
        inputs = inputs.to(text_encoder.get_input_embeddings().weight.device)
        out = text_encoder(**inputs, use_cache=False, return_dict=True).last_hidden_state.to(device, dtype)
        return out, torch.ones(out.shape[:2], dtype=torch.bool, device=device), inputs.input_ids[0].tolist()

    with torch.no_grad():
        embeds, mask, ids = encode(prompt)
        neg = neg_mask = None
        if guidance != 1.0:
            neg, neg_mask, _ = encode(negative_prompt)
    offsets = moss_prompt_offsets(tokenizer, prompt, max_sequence_length)
    if len(offsets) != embeds.shape[1]:
        raise RuntimeError("offsets do not line up with the encoder output")
    token_strings = [tokenizer.decode([i]) for i in ids]
    text_encoder = None
    _free(device)
    _log("prompt encoded, text encoder freed", t0, device)

    quantize = _quantize_moss if int8 else None
    n_layers = mod.MOSSImageTransformer.load_config(weights / "transformer")["num_layers"]
    off_idx = list(range(n_layers - offload_blocks, n_layers)) if offload_blocks else []
    transformer = load_streaming(
        mod.MOSSImageTransformer, weights / "transformer", device=device, dtype=dtype, quantize=quantize,
        placement=_placement("layers", off_idx, device),
    )
    fp32_matmul = maths == torch.float32
    if fp32_matmul:
        cast_linears(transformer, lambda name, m: True, torch.float32)
        if int8:
            from .quant import Int8Linear

            for layer in transformer.modules():
                if isinstance(layer, Int8Linear):
                    layer.compute_dtype = torch.float32
    scheduler = mod.MOSSImageScheduler.from_config(mod.MOSSImageScheduler.load_config(weights / "scheduler"))
    pipe = mod.MOSSImagePipeline(transformer=transformer, scheduler=scheduler)
    _log(f"transformer loaded ({'int8 blocks' if int8 else 'bf16'}, {len(off_idx)} blocks in CPU RAM)", t0, device)
    prompt_positions = [i for i, o in enumerate(offsets) if o is not None]
    rec = _recorder(prompt_positions, capture_layers, capture_steps, mode, "mean", head_chunk, variants)
    offloader = BlockOffloader([transformer.layers[i] for i in off_idx], device)
    with offloader, MossCapture(transformer, rec, cond_embeds=embeds, attn_chunk=attn_chunk), torch.no_grad():
        latents = pipe(
            prompt_embeds=embeds,
            prompt_attention_mask=mask,
            negative_prompt_embeds=neg,
            negative_prompt_attention_mask=neg_mask,
            height=height,
            width=width,
            num_inference_steps=num_steps,
            guidance_scale=guidance,
            uncond_skip_layers=uncond_skip_layers,
            generator=torch.Generator("cpu").manual_seed(seed),
            output_type="latent",
        ).images
    sigmas = [float(s) for s in pipe.scheduler.sigmas[:-1]]
    del pipe, transformer
    _free(device)
    _log("sampling done, transformer freed", t0, device)

    vae = AutoencoderKLFlux2.from_pretrained(weights / "vae", torch_dtype=torch.float32).to(device).eval()
    with torch.no_grad():
        z = latents.to(dtype=vae.dtype)
        bn, eps = vae.bn, vae.config.batch_norm_eps
        z = z * (bn.running_var + eps).sqrt().to(z).view(1, -1, 1, 1) + bn.running_mean.to(z).view(1, -1, 1, 1)
        b, c, h, w = z.shape
        z = z.reshape(b, c // 4, 2, 2, h, w).permute(0, 1, 4, 2, 5, 3).reshape(b, c // 4, 2 * h, 2 * w)
        image = vae.decode(z, return_dict=False)[0].clamp(-1, 1)
        image = VaeImageProcessor(vae_scale_factor=16).postprocess(image, output_type="pil")[0]
    del vae
    _free(device)
    _log("decoded", t0, device)

    steps, layers, maps, captured = _stack_variants(rec)
    return Trace(
        model=model_name,
        prompt=prompt,
        image=image,
        token_offsets=offsets,
        token_strings=token_strings,
        token_positions=prompt_positions,
        steps=steps,
        layers=layers,
        maps=maps,
        grid=rec.grid,
        variants=captured,
        meta={
            "variant": rec.variant_names[0],
            "seed": seed, "height": height, "width": width, "num_steps": num_steps, "guidance": guidance,
            "negative_prompt": negative_prompt, "uncond_skip_layers": list(uncond_skip_layers), "int8": int8,
            "mode": mode, "head_weighting": "mean", "attn_chunk": attn_chunk, "offload_blocks": offload_blocks,
            "dtype": str(dtype).replace("torch.", "") + (" storage, fp32 matmul" if fp32_matmul else ""), "sigmas": sigmas, "seconds": round(time.time() - t0, 1),
        },
    )
