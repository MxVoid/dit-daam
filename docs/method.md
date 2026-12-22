# How dit-daam computes attention maps

[DAAM](https://github.com/castorini/daam) uses cross-attention in Stable Diffusion to connect words to image regions.
Krea 2 and MOSS-Image process text and image tokens in a single attention layer.
dit-daam extracts the rows for image queries and the columns for text keys.

## Attention probabilities

For each head, let `i` be an image token, `t` a text token and `d` the head dimension.

```text
score(i, j) = dot(q[i], k[j]) / sqrt(d)
p(i, t)     = exp(score(i, t)) / sum_j exp(score(i, j))
```

The choice of keys in the denominator determines what a value means.

| Mode | Keys in the sum | Interpretation |
| --- | --- | --- |
| `all` | All valid image and text keys | Fraction of the patch’s total attention given to this token |
| `text` | Valid text keys only | Fraction of the patch’s text attention given to this token |

ComfyUI and ai-toolkit use `text`.
The offline runner defaults to `all`.
Use `--mode text` to match the integrations’ normalization.

Fused attention kernels can return the model output without storing the full attention matrix.
[core.py](../src/ditdaam/core.py) recomputes probabilities from the same queries and keys after normalization and rotary position encoding.
It processes heads in chunks while the original kernel computes the model output.

## Capture and aggregation

| | Krea 2 | MOSS-Image |
| --- | --- | --- |
| Token order | Text, then image | Image, then text |
| Transformer blocks | 28 | 42 |
| Attention heads | 48 query, 12 key/value | 24 |
| Text sequence | Drops 34 prefix tokens and keeps 5 suffix tokens | Keeps the full chat template |

The [ComfyUI hook](../src/ditdaam/comfy_hook.py) uses `optimized_attention_override`.
The [ai-toolkit hook](../src/ditdaam/sdpa_hook.py) intercepts PyTorch’s scaled dot product attention.
Both record the positive prompt during sampling.
Neither needs a second forward pass.

1. Average the attention heads, then average the captured blocks and steps.
2. Match words to token positions using character offsets. Matching ignores case and includes every whole-word occurrence.
3. Sum the maps for the tokens in each word or phrase.
4. Reshape the image tokens into a grid. A 1024 × 1024 image gives a 64 × 64 grid.
5. Apply optional Gaussian smoothing, resize with bicubic interpolation and scale each overlay separately.

For Krea 2, `--heads gate` weights heads by the model’s output gate.
To compare several methods on the same image, run with `--variants all-mean,all-gate,text-mean`.
Select one later with `render --variant text-mean`.

## Saved data

Live capture keeps a running sum for each image.
The [maps file](../src/ditdaam/mapfile.py) stores the average across captured blocks and steps.
Open it with `numpy.load(path, allow_pickle=False)`.

| Array | Contents |
| --- | --- |
| `maps` | Float16 values with shape `[text_tokens, image_tokens]` |
| `meta` | JSON with the prompt, character offsets, grid dimensions and capture settings |
| `image_png` | Optional PNG bytes, included by both integrations |

For individual blocks and steps, use an [offline trace](cli.md#generate-a-trace).
The averages in a maps file cannot recover that detail.

## Performance

One ComfyUI comparison on an RX 6800 XT took 393.1 seconds without capture and 401.6 seconds with capture.
That is about 2% longer for this Krea 2 Raw render at 1152 × 2048 and 28 steps.
With `--use-quad-cross-attention`, pixel values differed by 0.4 out of 255 on average between runs.

Offline generation at 1024 × 1024 on the same 16 GB card took about 4 minutes for Krea 2 Turbo and 7.5 minutes for MOSS-Image Base.
These runs used CPU offloading for 20 and 16 blocks respectively.
See [memory settings](cli.md#reduce-gpu-memory-use).

## Tests

Run the tests from the repository root.

```bash
python -m pip install -e ".[dev]"
python -m pytest
```

The CPU tests use small models with random weights.
For optional tokenizer checks, set `HF_TOKEN` with access to Krea 2 Turbo and run `scripts/fetch_test_tokenizers.sh` before pytest.

For ComfyUI tests, use a virtual environment at `.venv` and put ComfyUI checkouts under `.vendor/comfy-*`.
Run `scripts/test_comfy.sh` to exercise each checkout.
The nodes have been tested with ComfyUI 0.33.0 and 0.45.0.

For the ai-toolkit model tests, put a checkout of `ostris/ai-toolkit` at `.vendor/ai-toolkit`.
The tests use the transformer code from commit `beb9482` with small random weights.

The MOSS-Image [test fixture](../tests/fixtures/pipeline_moss_image.py) comes from [OpenMOSS-Team/MOSS-Image-Base](https://huggingface.co/OpenMOSS-Team/MOSS-Image-Base) under Apache 2.0.

## Citation

If you use dit-daam in research, please cite the original DAAM paper.

```bibtex
@inproceedings{tang2023daam,
    title = "What the {DAAM}: Interpreting Stable Diffusion Using Cross Attention",
    author = "Tang, Raphael  and
      Liu, Linqing  and
      Pandey, Akshat  and
      Jiang, Zhiying  and
      Yang, Gefei  and
      Kumar, Karun  and
      Stenetorp, Pontus  and
      Lin, Jimmy  and
      Ture, Ferhan",
    booktitle = "Proceedings of the 61st Annual Meeting of the Association for Computational Linguistics (Volume 1: Long Papers)",
    year = "2023",
    url = "https://aclanthology.org/2023.acl-long.310",
}
```
