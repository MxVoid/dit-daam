# dit-daam

dit-daam shows where **Krea 2** and **MOSS-Image** pay attention to each word in a prompt.
It records attention while the model generates an image.

![A corgi on a bench and eight heatmaps for words in the prompt](assets/krea2_corgi_sheet.jpg)

In this Krea 2 example, `red` and `hat` both light up the hat.
The map for `ball` picks out the tennis ball in the grass.
Each panel uses its own scale, with yellow marking the strongest attention.

## Quick start with ComfyUI

Start with a working Krea 2 (Turbo or Raw) or MOSS-Image (Base or SFT) workflow.
Extract `ComfyUI-dit-daam.zip` from the release into `ComfyUI/custom_nodes/` and restart ComfyUI.

To build from source instead, use Python 3.10 or later.

```bash
git clone https://github.com/MxVoid/dit-daam.git
cd dit-daam
python scripts/build_integrations.py
```

Copy `dist/ComfyUI-dit-daam` into `ComfyUI/custom_nodes/` and restart ComfyUI.

1. Insert **Attention Heatmap Capture** after any LoRAs and before the sampler.
2. Add **Attention Heatmap**. Connect the first node’s `capture` output and the decoded image.
3. Feed it the same CLIP model and positive prompt text you used to encode the prompt.
4. Connect `sheet` to **Preview Image** and run the workflow.

By default, the sheet shows up to eight words.

To look up other words without generating the image again, enable `save_maps` before running.
In **Attention Heatmap from File**, select the saved `.ditdaam.npz` file and fill in `words`.
Anyone who can access the file in the ComfyUI output folder can see the image and full prompt.

## Guides

- [ComfyUI](docs/comfyui.md) covers node inputs, masks and workflows with multiple sampling passes.
- [Command line](docs/cli.md) shows how to inspect a saved image or compare individual blocks and steps.
- [ai-toolkit](docs/ai-toolkit.md) explains how to save heatmaps alongside LoRA training samples.

## How it works

dit-daam adapts [DAAM](https://github.com/castorini/daam) to diffusion transformers.
It measures how much attention each image patch gives to the tokens in a word.
A map alone can’t tell you how removing that word would change the image.

See the [method and citation](docs/method.md) and [evaluation results](experiments/README.md).

## License

[Apache 2.0](LICENSE). Model weights have separate licenses.
