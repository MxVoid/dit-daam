# ai-toolkit

The extension saves a heatmap for each sample image generated during training.
It has been tested on small Krea 2 and MOSS-Image models.
A full training run is still unverified.

## Install

Extract `dit_daam-ai-toolkit.zip` from the release into `ai-toolkit/extensions/` and restart ai-toolkit.

To build from source instead, use Python 3.10 or later.

```bash
git clone https://github.com/MxVoid/dit-daam.git
cd dit-daam
python scripts/build_integrations.py
```

Copy `dist/dit_daam` into `ai-toolkit/extensions/`.
Restart ai-toolkit so it loads `extensions/dit_daam/__init__.py`.

## Enable heatmaps

Add `heatmaps: true` to the job’s existing `sample` section.
For a prompt like “a dog wearing a red hat”, you can request two panels with the following settings.

```yaml
sample:
  heatmaps: true
  heatmap_words: ["dog", "red hat"]
```

Omit `heatmap_words` if the prompts vary.
The extension will pick words from each prompt.

If your job has a separate `first_sample` section, set its heatmap options there.
Those settings apply only to the first sample.
Later samples use the options in `sample`.

| Setting | Default | Purpose |
| --- | --- | --- |
| `heatmaps` | `false` | Enable capture during sample generation. |
| `heatmap_words` | Automatic | Choose words or phrases for the sheet. |
| `heatmap_max_words` | `8` | Limit automatic word selection. |
| `heatmap_blocks` | `"all"` | Select blocks, for example `"1-5,23-26"`. |
| `heatmap_every` | `1` | Capture every Nth sampling step, starting at 0. |
| `heatmap_smooth` | `1.0` | Set the Gaussian standard deviation in grid cells. |
| `heatmap_save_maps` | `false` | Save maps for all prompt tokens. |

The environment variable `DITDAAM_HEATMAPS` overrides `heatmaps`.
Set it to `1` to enable capture or `0` to disable it.

## Find the output

A sample named `samples/001.jpg` produces a sheet in the job folder.

- `heatmaps/001.jpg`, the sample and its word overlays
- With `heatmap_save_maps: true`, the extension also writes `heatmaps/001.ditdaam.npz`.
  This file includes the image, full prompt and [saved maps](cli.md#inspect-saved-maps).

If a sheet is missing, check the training log for `[dit-daam]`.
The extension prints each distinct warning once per process.
If capture fails during sampling, the original sample is saved and the incomplete maps are discarded.
If none of the requested words occur in a prompt, you can still get a maps file without a sheet.
