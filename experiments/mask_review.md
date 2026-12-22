# CLIPSeg mask review

Each row records a visual check of a CLIPSeg mask. The [evaluation](README.md) excludes masks marked **bad**.
Two failed in the main runs and one failed in the held-out teapot image.
The table also includes a separate Krea 2 precision check (`krea2_dog_s0_bf16`).

| run | mask | verdict | note |
|---|---|---|---|
| krea2_dog_s0_bf16 | dog | ok | whole dog |
| krea2_dog_s0_bf16 | hat | ok | small hole at the crown |
| krea2_dog_s0_bf16 | red hat | ok | |
| moss_dog_s0 | dog | ok | |
| moss_dog_s0 | hat | **bad** | The dog wears a red hood. The mask covers its forehead and nose. |
| moss_dog_s0 | red hat | ok | follows the red hood |
| krea2_dog_s1 | dog | ok | |
| krea2_dog_s1 | hat | ok | misses part of the crown (conservative) |
| krea2_dog_s1 | red hat | ok | |
| krea2_dog_s2 | dog | ok | |
| krea2_dog_s2 | hat | ok | misses the crown (conservative) |
| krea2_dog_s2 | red hat | ok | |
| krea2_cat_s0 | cat | ok | |
| krea2_cat_s0 | chair | ok | |
| krea2_cat_s0 | blue chair | ok | |
| krea2_cat_s0 | window | ok | bright pane only (conservative) |
| krea2_umbrella_s0 | woman | ok | |
| krea2_umbrella_s0 | umbrella | ok | |
| krea2_umbrella_s0 | yellow umbrella | ok | |
| krea2_umbrella_s0 | street | ok | lower-right pavement only (conservative) |
| krea2_apple_s0 | apple | ok | |
| krea2_apple_s0 | red apple | ok | |
| krea2_apple_s0 | bottle | ok | |
| krea2_apple_s0 | green bottle | ok | |
| krea2_apple_s0 | table | ok | |
| moss_dog_s1 | dog | **bad** | The mask covers only a small patch of dark fur on the face. |
| moss_dog_s1 | hat | ok | some holes |
| moss_dog_s1 | red hat | ok | |
| moss_dog_s2 | dog | ok | face only, misses body fur (conservative) |
| moss_dog_s2 | hat | ok | |
| moss_dog_s2 | red hat | ok | |
| moss_cat_s0 | cat | ok | |
| moss_cat_s0 | chair | ok | front sofa back + right chair |
| moss_cat_s0 | blue chair | ok | |
| moss_cat_s0 | window | ok | bright panes, patchy (conservative) |
| moss_umbrella_s0 | woman | ok | |
| moss_umbrella_s0 | umbrella | ok | |
| moss_umbrella_s0 | yellow umbrella | ok | |
| moss_umbrella_s0 | street | ok, narrow | The mask covers the road. The map also includes buildings. |
| moss_apple_s0 | apple | ok | includes part of the second red fruit (left) |
| moss_apple_s0 | red apple | ok | |
| moss_apple_s0 | bottle | ok | |
| moss_apple_s0 | green bottle | ok | |
| moss_apple_s0 | table | ok | |
| krea2_dog_s0 | dog | ok | |
| krea2_dog_s0 | hat | ok | |
| krea2_dog_s0 | red hat | ok | |
| krea2_horse_s0 | horse | ok | held-out prompt |
| krea2_horse_s0 | brown horse | ok | |
| krea2_horse_s0 | field | ok | |
| krea2_horse_s0 | sky | ok | |
| krea2_teapot_s0 | teapot | ok | held-out prompt |
| krea2_teapot_s0 | white teapot | ok | |
| krea2_teapot_s0 | cup | ok | |
| krea2_teapot_s0 | blue cup | ok | |
| krea2_teapot_s0 | counter | **bad** | wall patches and a sliver of counter |
