"""`--recipe FILE`: a JSON file with a single-file transformer, a LoRA chain and sampler settings (e.g. copied
from a ComfyUI workflow), so the offline runner can reproduce that setup."""

import json

import pytest
import torch
from diffusers import FlowMatchEulerDiscreteScheduler, Krea2Pipeline

from ditdaam.cli import MODELS, build_parser, parse_lora_arg, run_kwargs
from ditdaam.comfy_sampling import flux_time_shift, install_er_sde, simple_sigmas
from ditdaam.recipes import load_recipe

RECIPE = {
    "transformer_file": "diffusion_models/krea2_raw_fp8_scaled.safetensors",
    "loras": [["loras/turbo.safetensors", 0.4], ["loras/style.safetensors", 1.5]],
    "size": [1152, 2048],
    "steps": 28,
    "guidance": 0.0,
    "sampler": "er_sde",
}


def parse(*extra):
    return run_kwargs(build_parser().parse_args(["run", "--weights", "W", "--prompt", "p", "--out", "o", *extra]))


def write(tmp_path, recipe=RECIPE, name="recipe.json"):
    path = tmp_path / name
    path.write_text(json.dumps(recipe))
    return path


def test_recipe_file_sets_transformer_loras_and_sampling(tmp_path):
    path = write(tmp_path)
    family, kw = parse("--model", "krea2-raw", "--recipe", str(path), "--comfy-models", "/m")
    assert family == "krea2"
    assert kw["transformer_file"] == "/m/diffusion_models/krea2_raw_fp8_scaled.safetensors"
    assert kw["loras"] == [("/m/loras/turbo.safetensors", 0.4), ("/m/loras/style.safetensors", 1.5)]
    assert (kw["num_steps"], kw["width"], kw["height"], kw["guidance"]) == (28, 1152, 2048, 0.0)
    assert kw["sampler"] == "er_sde"


def test_recipe_paths_resolve_next_to_the_file_without_comfy_models(tmp_path):
    _, kw = parse("--model", "krea2-raw", "--recipe", str(write(tmp_path)))
    assert kw["transformer_file"] == str(tmp_path / "diffusion_models" / "krea2_raw_fp8_scaled.safetensors")
    assert kw["loras"][0] == (str(tmp_path / "loras" / "turbo.safetensors"), 0.4)


def test_windows_comfy_models_folder_keeps_backslashes(tmp_path):
    recipe = dict(RECIPE, loras=[["loras\\turbo.safetensors", 0.4]])
    _, kw = parse("--model", "krea2-raw", "--recipe", str(write(tmp_path, recipe)), "--comfy-models", r"C:\Comfy\models")
    assert kw["transformer_file"] == r"C:\Comfy\models\diffusion_models\krea2_raw_fp8_scaled.safetensors"
    assert kw["loras"] == [(r"C:\Comfy\models\loras\turbo.safetensors", 0.4)]


def test_absolute_recipe_paths_are_kept(tmp_path):
    recipe = {"transformer_file": str(tmp_path / "t.safetensors")}
    _, kw = parse("--model", "krea2-raw", "--recipe", str(write(tmp_path, recipe)), "--comfy-models", "/m")
    assert kw["transformer_file"] == str(tmp_path / "t.safetensors")


def test_explicit_flags_override_the_recipe(tmp_path):
    _, kw = parse("--model", "krea2-raw", "--recipe", str(write(tmp_path)), "--steps", "10", "--size", "1024x1024",
                  "--lora", "X.safetensors:0.5", "--sampler", "pipeline", "--guidance", "3.5")
    assert (kw["num_steps"], kw["width"], kw["height"], kw["guidance"]) == (10, 1024, 1024, 3.5)
    assert kw["loras"] == [("X.safetensors", 0.5)] and kw["sampler"] == "pipeline"


def test_unknown_recipe_keys_are_refused(tmp_path):
    with pytest.raises(ValueError, match="stepz"):
        load_recipe(write(tmp_path, {"stepz": 3}))


def test_no_workflow_presets_in_the_model_list():
    assert set(MODELS) == {"krea2-turbo", "krea2-raw", "moss-base", "moss-sft"}


def test_turbo_defaults_unchanged():
    _, kw = parse("--model", "krea2-turbo")
    assert kw["transformer_file"] is None and kw["loras"] == [] and kw["sampler"] == "pipeline"
    assert (kw["num_steps"], kw["width"], kw["height"], kw["guidance"]) == (8, 1024, 1024, 0.0)


def test_lora_arg_keeps_windows_drive_colon():
    assert parse_lora_arg(r"C:\l\a.safetensors:0.4") == (r"C:\l\a.safetensors", 0.4)
    assert parse_lora_arg(r"C:\l\a.safetensors") == (r"C:\l\a.safetensors", 1.0)
    assert parse_lora_arg("b.safetensors:-1.5") == ("b.safetensors", -1.5)


def tiny_pipe():
    from test_krea2_capture import tiny_model

    return Krea2Pipeline(scheduler=FlowMatchEulerDiscreteScheduler(), vae=None, text_encoder=None, tokenizer=None,
                         transformer=tiny_model())
def run_tiny(pipe, seed):
    seen = []
    hook = pipe.transformer.register_forward_pre_hook(lambda m, a, kw: seen.append(kw["timestep"].clone()), with_kwargs=True)
    out = pipe(prompt_embeds=torch.randn(1, 5, 3, 32, generator=torch.Generator().manual_seed(0)),
               prompt_embeds_mask=torch.ones(1, 5, dtype=torch.bool), guidance_scale=0.0, num_inference_steps=4,
               height=64, width=64, generator=torch.Generator("cpu").manual_seed(seed), output_type="latent").images
    hook.remove()
    return out, torch.cat(seen)


def test_er_sde_drives_krea2_pipeline_with_comfy_sigmas():
    pipe = tiny_pipe()
    install_er_sde(pipe, steps=4, height=64, width=64, seed=3, device="cpu")
    out, timesteps = run_tiny(pipe, seed=3)
    expected = simple_sigmas(4, 1.15)[:-1].clone()
    expected[0] = flux_time_shift(1.15, 1.0, 1.0 - 1e-4)  # first sigma offset like ComfyUI
    assert torch.allclose(timesteps, expected)
    assert torch.isfinite(out).all()
    install_er_sde(pipe, steps=4, height=64, width=64, seed=3, device="cpu")
    again, _ = run_tiny(pipe, seed=3)
    assert again.equal(out)  # seeded: same seed, same picture
