# Evaluation

We compared each word’s heatmap with a CLIPSeg mask for that word.
A higher AUROC means that cells inside the mask tend to receive more attention than cells outside it.
Chance is 0.5.

| Attention averaged over all blocks and steps | Krea 2 Turbo | MOSS-Image Base |
| --- | ---: | ---: |
| All keys | 0.935 | 0.888 |
| Text keys only | 0.955 | 0.923 |
| All keys, heads weighted by the output gate | 0.919 | N/A |
| All keys, smoothed | 0.983 | 0.954 |
| Text keys only, smoothed | 0.983 | 0.954 |
| All keys, gate weighted and smoothed | 0.977 | N/A |

Text-only attention scored higher on the raw maps for both models.
After smoothing, the all-key and text-only scores matched to three decimal places.
Smoothing used a Gaussian filter with a standard deviation of one grid cell.

## Test images

Each model generated six 1024 × 1024 images from four prompts.
The dog prompt used seeds 0, 1 and 2. The other prompts used seed 0.

- a dog wearing a red hat
- a cat sitting on a blue chair next to a window
- a woman holding a yellow umbrella on a rainy city street
- a red apple and a green bottle on a wooden table

Krea 2 Turbo used 8 steps and int8 transformer weights.
MOSS-Image Base used 28 steps and guidance 3.

![Krea 2 Turbo heatmaps for a dog wearing a red hat](../assets/krea2_dog_s1.jpg)
![MOSS-Image Base heatmaps for the same prompt](../assets/moss_dog_s2.jpg)

Krea 2 Turbo is above, MOSS-Image Base below.
Both examples average all blocks and steps with one cell of smoothing.

## Reading the scores

The [Krea 2 tables](krea2_summary.md) and [MOSS-Image tables](moss_summary.md) include three other measures.

- **Mass** is the fraction of attention inside the mask.
- **Area** is the fraction of the grid the mask covers.
- **Pointing** scores 1 if the highest value falls inside the mask and 0 otherwise.

The overall averages include 19 word or phrase maps for Krea 2 and 17 for MOSS-Image.
Rows like `red->green bottle` compare one word with a different mask.
They are excluded from the averages.

The [mask review](mask_review.md) records two exclusions from the main evaluation.
One MOSS-Image mask for `hat` covered the dog’s face.
Another mask for `dog` covered only a small patch of fur.
Even the retained masks can be narrow. For example, the street mask covers only the road.

## Color words

For the apple and bottle prompt, the MOSS-Image map for `red` placed 33% of its attention on the red apple and 7% on the green bottle.
For `green`, the bottle received 31% and the apple 9%.
These are the unsmoothed `all-mean` measurements for one image.

![Krea 2 maps for the apple and bottle prompt](../assets/krea2_apple_s0.jpg)
![MOSS-Image maps for the apple and bottle prompt](../assets/moss_apple_s0.jpg)

## Blocks and steps

This comparison uses unsmoothed maps with all keys and equal head weights.
The subset scores below use object words only, so the baselines differ from the first table.

### Krea 2 Turbo

Restricting the average to blocks 1–5 and 23–26 and steps 1–7 raised AUROC from 0.927 to 0.974.
The selection was made on the same six images.
On two held-out prompts, a horse in a field and a teapot beside a cup, AUROC rose from 0.955 to 0.981 across five object words.
The counter mask failed review.

![Krea 2 attention maps for the held-out horse prompt](../assets/krea2_horse_s0.jpg)

Step 0 scored 0.798. Every later step scored above 0.91.

![Krea 2 AUROC by block](../assets/krea2_by_layer.png)
![Krea 2 AUROC by step](../assets/krea2_by_step.png)

### MOSS-Image Base

Averaging all blocks scored 0.877 on object words, compared with 0.868 for blocks 17–34.
Block 8 had the best individual score. Block 7 often highlighted the background.

![MOSS-Image maps for dog, one panel per block](../assets/moss_dog_s2_dog_by_layer.jpg)

AUROC rose from 0.681 at step 0 to 0.888 at step 7 and fell to 0.826 by step 27.

![MOSS-Image AUROC by block](../assets/moss_by_layer.png)
![MOSS-Image AUROC by step](../assets/moss_by_step.png)

## Limits

The three Krea 2 dog images look very similar.
With only four distinct prompts and approximate masks, the scores are most useful for comparing settings on the same images.
They do not establish accuracy on other prompts or checkpoints.

See the [scoring commands](../docs/cli.md#compare-blocks-and-steps) and [attention calculation](../docs/method.md).
