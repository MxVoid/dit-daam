# Command line

Use `dit-daam maps` if you already have a `.ditdaam.npz` file from ComfyUI or ai-toolkit.
It runs on CPU without model weights.

Use [`dit-daam run`](#generate-a-trace) to generate a new image and keep the attention maps for each block and step.

## Install

Use Python 3.11 or later in a virtual environment.
From the repository root, install the package and its dependencies, including PyTorch 2.9 or later.

```bash
python -m pip install -e .
dit-daam --help
```

## Inspect saved maps

Enable `save_maps` in ComfyUI or `heatmap_save_maps` in ai-toolkit before generating.
Share a maps file only if you also want to share its full prompt and image.
Keep the original archive format.
The reader accepts up to 8,192 tokens, 65,536 grid cells and 67,108,864 map values in total.
Use traces, model folders and recipes from trusted sources.

Run these examples from the folder containing the maps file.
Replace `maps_00001_.ditdaam.npz` with your filename.

```bash
dit-daam maps maps_00001_.ditdaam.npz --tokens
dit-daam maps maps_00001_.ditdaam.npz --words wooden "tennis ball"
```

The first command lists the prompt tokens.
The second writes `maps_00001_sheet.png` and one PNG per matched word or phrase.
Use `--out overlays` to put them in a separate folder.
If a word would overwrite another output in the same command, the filename gets a suffix such as `-2`.

![New words drawn from the saved corgi image](../assets/krea2_corgi_from_file.jpg)

### Look up a pixel

To find the words associated with the scarf in the [corgi example](../README.md), use pixel coordinates from the original 1024 × 1024 image.

```bash
dit-daam maps maps_00001_.ditdaam.npz --at 600,470
```

The command prints a ranking and writes `maps_00001_at_600_470.png`.
The ring marks the selected pixel. In this example, `scarf` ranks first and `blue` second.

![The scarf marked with a ring and heatmaps for the highest ranked words](../assets/spot_sheet.jpg)

**Share** is the fraction of text attention a word gets at that location.
**Lift** divides that share by the word’s average across the image.
Here `scarf` receives 9.2% of the text attention, about 11 times its usual share.

The ranking uses the difference between local and average share.
A word that gets a lot of attention everywhere can rank below a word specific to the scarf.

- `--smooth 0` reads one grid cell without blending in neighboring cells.
- `--top 3` limits the sheet to three words. The terminal still lists the full ranking.
- Use `--at` on its own, without `--words` or `--tokens`.

## Generate a trace

The runner expects a local Diffusers model directory and defaults to the `cuda` device.
Replace the weights path with your model directory.
Krea 2 requires access to the gated weights.
For MOSS-Image the directory must include the [reviewed pipeline file](../tests/fixtures/pipeline_moss_image.py).
The runner checks its SHA-256 hash and runs those same bytes.

```bash
dit-daam run --model krea2-turbo --weights /path/to/Krea-2-Turbo \
  --prompt "a dog wearing a red hat" --words dog "red hat" --out runs/dog
```

The combined image is in `runs/dog/overlays/sheet.png`.
The same directory contains individual overlays and sheets for each block and step.
Use `--no-sweeps` to skip those extra sheets.

Keep `image.png`, `trace.json` and `trace.pt` together in `runs/dog/`.
The commands below take that directory as input.

### Model defaults

| `--model` | Steps | Guidance | Transformer blocks |
| --- | ---: | ---: | --- |
| `krea2-turbo` | 8 | 0 | int8 weights |
| `krea2-raw` | 52 | 3.5 | int8 weights |
| `moss-base` | 28 | 3 | bf16 weights |
| `moss-sft` | 28 | 3 | bf16 weights |

All four default to `--size 1024x1024` and `--seed 0`.
Use multiples of 16 for width and height.

With `--int8`, MOSS-Image keeps the query projection in floating point.
The other linear layers in each transformer block use int8 weights.

### Compare blocks and steps

```bash
dit-daam tokens runs/dog
dit-daam render runs/dog --words dog hat --layers 1-5,23-26 \
  --use-steps 1-7 --smooth 1 --out runs/dog/selected
dit-daam score runs/dog --words dog hat "red:red hat"
```

- `tokens` lists the text stored in the trace.
- `render` averages the selected blocks and steps. Indices start at zero and ranges include both ends.
- `score` compares the trace with CLIPSeg masks. Here `"red:red hat"` compares the map for `red` with the mask for `red hat`.

Scoring uses the original trace, independent of the last render.
It downloads `CIDAS/clipseg-rd64-refined` on first use and writes masks and JSON scores to `runs/dog/score/`.
See [evaluation results](../experiments/README.md) for help interpreting the scores.

To limit what the trace stores, pass `--capture-layers` or `--capture-steps` to `run`.
You can only render blocks and steps you captured.
Write ranges in ascending order, such as `1-5,23-26`.

### Use a Krea 2 checkpoint and LoRAs

Save the following as `recipe.json` and edit the paths to match your files.

```json
{
  "transformer_file": "diffusion_models/krea2_raw_fp8_scaled.safetensors",
  "loras": [["loras/krea2_turbo_lora_rank_64_bf16.safetensors", 1.0]],
  "size": [1024, 1024],
  "steps": 8,
  "guidance": 0.0,
  "sampler": "er_sde"
}
```

```bash
dit-daam run --model krea2-raw --weights /path/to/Krea-2-Raw \
  --recipe recipe.json --comfy-models /path/to/ComfyUI/models \
  --prompt "a dog wearing a red hat" --out runs/recipe
```

The runner still uses the Diffusers folder for the tokenizer, text encoder, model configuration and VAE.
Relative recipe paths start in `--comfy-models` or, if omitted, the recipe’s directory.
Command line options override recipe values.
The `er_sde` sampler uses the simple schedule.

### Reduce GPU memory use

- `--offload-blocks N` keeps the last N blocks in CPU memory and transfers them as needed.
- `--attn-chunk N` processes N queries at a time. The default is 1024.
- `--head-chunk N` limits how many heads the map calculation processes together. The default is 8.

Keep `--dtype auto` for Krea 2. Half precision (`fp16`) can overflow.
See [measured timings](method.md#performance) and `dit-daam run --help` for more detail.
