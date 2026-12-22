# ComfyUI

Follow the [installation steps](../README.md#quick-start-with-comfyui) to add the four nodes in the `dit-daam` category.
They use the host’s PyTorch, NumPy and Pillow packages.

## Capture a heatmap

**Attention Heatmap Capture** takes the model after the last LoRA.
Connect its `model` output to the sampler and its `capture` output to **Attention Heatmap**.
Leave the sampler and VAE connections in place.

| Input on Attention Heatmap | Connect to |
| --- | --- |
| `capture` | Attention Heatmap Capture → `capture` |
| `image` | VAE Decode → `IMAGE` |
| `clip` | The CLIP model used for the positive prompt |
| `text` | The exact positive prompt string, before encoding |

Use a shared text input for both nodes so the prompts stay in sync.
Connect `sheet` to **Preview Image** or **Save Image**.

For the [corgi example](../README.md), the model was Krea 2 Raw with the Turbo LoRA at strength 1.0.
It ran at 1024 × 1024 for 8 steps with Euler, the simple schedule and CFG 1.

**Prompt**

> a photo of a corgi wearing a red knitted hat and a blue scarf, sitting on a wooden park bench, a yellow tennis ball on the grass in front of the bench, autumn trees in the background

Set `words` to `corgi, hat, red, scarf, blue, bench, ball, trees`.
You can also enter phrases such as `red knitted hat`.
Leave the field empty to pick the first `max_words` content words automatically.

## Outputs

| Output | Contents |
| --- | --- |
| `sheet` | The original image and a labeled panel for each word |
| `overlays` | One full-size image per matched word |
| `masks` | One full-size mask per matched word, scaled from 0 to 1 |

The same nodes work with MOSS-Image.
This example uses MOSS-Image Base at 25 steps and CFG 3.

![MOSS-Image heatmaps for a black cat on a green armchair by a window](../assets/moss_cat_sheet.jpg)

## Inspect a saved image

**Attention Heatmap** leaves map saving off by default.
Turn on `save_maps` before running to save the full prompt, the image and every token’s map.
A typical path is
`ComfyUI/output/dit-daam/maps_00001_.ditdaam.npz`.
The file picker lists maps under the ComfyUI output directory, newest first.
Anyone who can browse ComfyUI outputs can access these files.
Check older workflows for an explicit `save_maps` setting.
Switching it off leaves existing maps in place.

- **Attention Heatmap from File** takes a file and a new list of words. It returns the same three outputs as **Attention Heatmap**.
- **Attention Heatmap at Spot** takes pixel coordinates in the original image, measured from the top left. It returns a `sheet` of the top matches and the full ranking as `words` text.

Both nodes work without running the sampler.
The [command line guide](cli.md#inspect-saved-maps) shows how to read the rankings.

## Settings

| Node | Setting | Default | Effect |
| --- | --- | --- | --- |
| Capture | `enabled` | `true` | Turn off to pass the model through unchanged. |
| Capture | `blocks` | `all` | Select blocks by number, for example `1-5,23-26`. |
| Capture | `every_nth_step` | `1` | Set to `2` to capture steps 0, 2, 4 and so on. |
| Heatmap | `run` | `-1` | Pick the newest pass that matches the decoded image size. |
| Heatmap | `save_maps` | `false` | Save a file for later inspection. |
| Heatmap | `filename_prefix` | `dit-daam/maps` | Set the folder and file prefix under the output directory. |
| Heatmap and From File | `max_words` | `8` | Limit automatic word selection. |
| At Spot | `top` | `6` | Choose how many words to show on the sheet. |
| All three display nodes | `smooth` | `1.0` | Blur the map in grid cells. Set to `0` for raw values. |
| All three display nodes | `opacity` | `0.6` | Adjust the overlay strength. |

## Size limits

Use up to 64 words or phrases per sheet.
A batch can produce up to 64 overlays and 67,108,864 overlay pixels in total.
Each image can have up to 16,777,216 pixels and 8,192 pixels along either side.
If a batch exceeds these limits, choose fewer words or split it into smaller batches.

## Troubleshooting

**The sheet only shows the original image.** Check that capture is enabled and that the sampler uses its model output.
Check the prompt text and requested words.
Look for `dit-daam` warnings in the ComfyUI console.

**The workflow has multiple sampling passes.** Connect the image directly from VAE Decode, before resizing or cropping.
If no pass matches the image size, automatic selection skips the heatmap and logs a warning.
When two passes have the same dimensions, the newest wins.
Set `run` to `-2` for the previous pass, or use a specific pass number starting at `0`.

**Multiple positive conditions.** A heatmap needs one positive prompt per sampling pass.
If ComfyUI combines several positive conditions, generation continues without a heatmap for that pass.
Negative prompts used for guidance are fine.

If capture stops partway through a pass, dit-daam discards the incomplete maps.

Use a single GPU for sampling.
Flux is untested. Video and multi-encoder prompts are outside the supported workflows.
