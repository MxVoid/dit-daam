# Krea 2 Turbo scores

[Evaluation setup and metrics](README.md) · [Mask review](mask_review.md)

## Overall

Six runs, 19 maps in the averages and 33 comparisons in the word table.

`all` includes image and text keys. `text` includes only text keys.
`mean` gives each head equal weight. `gate` uses the output gate.
The suffix `_smooth1` means Gaussian smoothing with a standard deviation of one grid cell.

| variant | AUROC | mass in mask | mask area | pointing |
|---|---|---|---|---|
| all-gate | 0.919 | 0.45 | 0.24 | 0.95 |
| all-gate_smooth1 | 0.977 | 0.44 | 0.24 | 0.95 |
| all-mean | 0.935 | 0.45 | 0.24 | 1.00 |
| all-mean_smooth1 | 0.983 | 0.45 | 0.24 | 0.95 |
| text-mean | 0.955 | 0.44 | 0.24 | 1.00 |
| text-mean_smooth1 | 0.983 | 0.44 | 0.24 | 0.95 |

## Per word

These rows use `all-gate` without smoothing.
An arrow separates the mapped word from the mask used to score it.

| run | word | AUROC | mass | area | point |
|---|---|---|---|---|---|
| krea2_apple_s0 | apple | 0.943 | 0.51 | 0.21 | 1 |
| krea2_apple_s0 | bottle | 0.948 | 0.52 | 0.23 | 0 |
| krea2_apple_s0 | table | 0.904 | 0.42 | 0.24 | 1 |
| krea2_apple_s0 | red->red apple | 0.976 | 0.56 | 0.21 | 1 |
| krea2_apple_s0 | red->green bottle | 0.257 | 0.09 | 0.23 | 0 |
| krea2_apple_s0 | green->green bottle | 0.978 | 0.56 | 0.23 | 1 |
| krea2_apple_s0 | green->red apple | 0.252 | 0.08 | 0.21 | 0 |
| krea2_cat_s0 | cat | 0.954 | 0.47 | 0.19 | 1 |
| krea2_cat_s0 | chair | 0.862 | 0.49 | 0.29 | 1 |
| krea2_cat_s0 | window | 0.935 | 0.48 | 0.25 | 1 |
| krea2_cat_s0 | blue chair | 0.915 | 0.50 | 0.28 | 1 |
| krea2_cat_s0 | blue->blue chair | 0.948 | 0.51 | 0.28 | 1 |
| krea2_cat_s0 | blue->cat | 0.366 | 0.13 | 0.19 | 0 |
| krea2_dog_s0 | dog | 0.825 | 0.60 | 0.46 | 1 |
| krea2_dog_s0 | hat | 0.935 | 0.32 | 0.14 | 1 |
| krea2_dog_s0 | red hat | 0.975 | 0.44 | 0.17 | 1 |
| krea2_dog_s0 | red->red hat | 0.978 | 0.51 | 0.17 | 1 |
| krea2_dog_s0 | red->dog | 0.244 | 0.23 | 0.46 | 0 |
| krea2_dog_s1 | dog | 0.859 | 0.59 | 0.42 | 1 |
| krea2_dog_s1 | hat | 0.914 | 0.27 | 0.12 | 1 |
| krea2_dog_s1 | red hat | 0.972 | 0.45 | 0.18 | 1 |
| krea2_dog_s1 | red->red hat | 0.973 | 0.51 | 0.18 | 1 |
| krea2_dog_s1 | red->dog | 0.263 | 0.20 | 0.42 | 0 |
| krea2_dog_s2 | dog | 0.813 | 0.58 | 0.44 | 1 |
| krea2_dog_s2 | hat | 0.909 | 0.26 | 0.12 | 1 |
| krea2_dog_s2 | red hat | 0.963 | 0.41 | 0.16 | 1 |
| krea2_dog_s2 | red->red hat | 0.963 | 0.46 | 0.16 | 1 |
| krea2_dog_s2 | red->dog | 0.252 | 0.22 | 0.44 | 0 |
| krea2_umbrella_s0 | woman | 0.965 | 0.46 | 0.22 | 1 |
| krea2_umbrella_s0 | umbrella | 0.968 | 0.43 | 0.19 | 1 |
| krea2_umbrella_s0 | street | 0.899 | 0.31 | 0.16 | 1 |
| krea2_umbrella_s0 | yellow->yellow umbrella | 0.980 | 0.47 | 0.19 | 1 |
| krea2_umbrella_s0 | yellow->woman | 0.482 | 0.15 | 0.22 | 0 |

## Blocks

Each entry gives the block number and its mean AUROC in parentheses.

### `all-gate`

- **Highest** 24 (0.960), 26 (0.959), 1 (0.955), 5 (0.947), 2 (0.934), 25 (0.927), 23 (0.923), 4 (0.921)
- **Lowest** 12 (0.815), 10 (0.790), 11 (0.772), 14 (0.759), 0 (0.611)

### `all-gate_smooth1`

- **Highest** 5 (0.981), 24 (0.977), 1 (0.967), 4 (0.965), 26 (0.964), 2 (0.954), 3 (0.950), 6 (0.948)
- **Lowest** 12 (0.868), 16 (0.852), 15 (0.830), 14 (0.829), 0 (0.670)

### `all-mean`

- **Highest** 24 (0.961), 26 (0.960), 1 (0.956), 5 (0.950), 2 (0.938), 4 (0.922), 25 (0.921), 23 (0.918)
- **Lowest** 15 (0.798), 11 (0.789), 10 (0.784), 14 (0.750), 0 (0.629)

### `all-mean_smooth1`

- **Highest** 5 (0.982), 24 (0.978), 7 (0.971), 4 (0.968), 1 (0.968), 26 (0.965), 9 (0.959), 3 (0.956)
- **Lowest** 17 (0.875), 12 (0.837), 14 (0.831), 15 (0.813), 0 (0.684)

### `text-mean`

- **Highest** 26 (0.979), 2 (0.972), 24 (0.969), 23 (0.964), 5 (0.961), 4 (0.954), 22 (0.947), 3 (0.943)
- **Lowest** 15 (0.879), 14 (0.874), 10 (0.852), 12 (0.837), 0 (0.557)

### `text-mean_smooth1`

- **Highest** 26 (0.983), 5 (0.981), 24 (0.981), 23 (0.977), 2 (0.977), 4 (0.972), 22 (0.968), 9 (0.967)
- **Lowest** 14 (0.927), 1 (0.912), 15 (0.910), 12 (0.875), 0 (0.572)

## Steps

Mean AUROC at each sampling step, averaged over all blocks.

### Raw

| Step | all-gate | all-mean | text-mean |
| ---: | ---: | ---: | ---: |
| 0 | 0.786 | 0.798 | 0.833 |
| 1 | 0.901 | 0.912 | 0.930 |
| 2 | 0.913 | 0.926 | 0.940 |
| 3 | 0.914 | 0.929 | 0.942 |
| 4 | 0.911 | 0.926 | 0.943 |
| 5 | 0.909 | 0.924 | 0.945 |
| 6 | 0.910 | 0.924 | 0.949 |
| 7 | 0.922 | 0.931 | 0.960 |

### Smoothed

| Step | all-gate | all-mean | text-mean |
| ---: | ---: | ---: | ---: |
| 0 | 0.922 | 0.926 | 0.939 |
| 1 | 0.968 | 0.974 | 0.974 |
| 2 | 0.970 | 0.978 | 0.975 |
| 3 | 0.966 | 0.979 | 0.973 |
| 4 | 0.962 | 0.978 | 0.973 |
| 5 | 0.958 | 0.977 | 0.973 |
| 6 | 0.961 | 0.977 | 0.976 |
| 7 | 0.971 | 0.978 | 0.983 |
