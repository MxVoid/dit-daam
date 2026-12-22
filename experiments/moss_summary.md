# MOSS-Image Base scores

[Evaluation setup and metrics](README.md) · [Mask review](mask_review.md)

## Overall

Six runs, 17 maps in the averages and 30 comparisons in the word table.
Excluded `moss_dog_s0/hat`, `moss_dog_s1/dog` and `moss_dog_s1/red->dog` because two reference masks failed review.

`all` includes image and text keys. `text` includes only text keys.
`mean` gives each head equal weight.
The suffix `_smooth1` means Gaussian smoothing with a standard deviation of one grid cell.

| variant | AUROC | mass in mask | mask area | pointing |
|---|---|---|---|---|
| all-mean | 0.888 | 0.41 | 0.19 | 0.94 |
| all-mean_smooth1 | 0.954 | 0.40 | 0.19 | 0.94 |
| text-mean | 0.923 | 0.35 | 0.19 | 0.94 |
| text-mean_smooth1 | 0.954 | 0.35 | 0.19 | 0.88 |

## Per word

These rows use `all-mean` without smoothing.
An arrow separates the mapped word from the mask used to score it.

| run | word | AUROC | mass | area | point |
|---|---|---|---|---|---|
| moss_apple_s0 | apple | 0.979 | 0.48 | 0.10 | 1 |
| moss_apple_s0 | bottle | 0.972 | 0.30 | 0.07 | 1 |
| moss_apple_s0 | table | 0.684 | 0.38 | 0.29 | 1 |
| moss_apple_s0 | red->red apple | 0.972 | 0.33 | 0.09 | 1 |
| moss_apple_s0 | red->green bottle | 0.722 | 0.07 | 0.07 | 0 |
| moss_apple_s0 | green->green bottle | 0.986 | 0.31 | 0.07 | 1 |
| moss_apple_s0 | green->red apple | 0.708 | 0.09 | 0.09 | 0 |
| moss_cat_s0 | cat | 0.972 | 0.49 | 0.15 | 1 |
| moss_cat_s0 | chair | 0.783 | 0.44 | 0.26 | 1 |
| moss_cat_s0 | window | 0.761 | 0.32 | 0.22 | 1 |
| moss_cat_s0 | blue chair | 0.859 | 0.48 | 0.27 | 0 |
| moss_cat_s0 | blue->blue chair | 0.927 | 0.50 | 0.27 | 1 |
| moss_cat_s0 | blue->cat | 0.526 | 0.14 | 0.15 | 0 |
| moss_dog_s0 | dog | 0.900 | 0.66 | 0.40 | 1 |
| moss_dog_s0 | red hat | 0.913 | 0.28 | 0.11 | 1 |
| moss_dog_s0 | red->red hat | 0.944 | 0.33 | 0.11 | 1 |
| moss_dog_s0 | red->dog | 0.509 | 0.32 | 0.40 | 0 |
| moss_dog_s1 | hat | 0.881 | 0.27 | 0.12 | 1 |
| moss_dog_s1 | red hat | 0.942 | 0.42 | 0.19 | 1 |
| moss_dog_s1 | red->red hat | 0.961 | 0.43 | 0.19 | 1 |
| moss_dog_s2 | dog | 0.935 | 0.41 | 0.18 | 1 |
| moss_dog_s2 | hat | 0.940 | 0.46 | 0.20 | 1 |
| moss_dog_s2 | red hat | 0.977 | 0.54 | 0.24 | 1 |
| moss_dog_s2 | red->red hat | 0.985 | 0.57 | 0.24 | 1 |
| moss_dog_s2 | red->dog | 0.555 | 0.14 | 0.18 | 0 |
| moss_umbrella_s0 | woman | 0.947 | 0.42 | 0.14 | 1 |
| moss_umbrella_s0 | umbrella | 0.987 | 0.31 | 0.06 | 1 |
| moss_umbrella_s0 | street | 0.660 | 0.27 | 0.22 | 1 |
| moss_umbrella_s0 | yellow->yellow umbrella | 0.991 | 0.28 | 0.06 | 1 |
| moss_umbrella_s0 | yellow->woman | 0.596 | 0.12 | 0.14 | 0 |

## Blocks

Each entry gives the block number and its mean AUROC in parentheses.

### `all-mean`

- **Highest** 8 (0.905), 31 (0.882), 28 (0.872), 29 (0.867), 27 (0.867), 32 (0.864), 19 (0.864), 25 (0.862)
- **Lowest** 35 (0.698), 16 (0.677), 0 (0.651), 37 (0.615), 7 (0.514)

### `all-mean_smooth1`

- **Highest** 28 (0.956), 31 (0.956), 25 (0.955), 32 (0.955), 33 (0.951), 19 (0.951), 8 (0.951), 29 (0.950)
- **Lowest** 38 (0.766), 35 (0.759), 0 (0.730), 37 (0.631), 7 (0.508)

### `text-mean`

- **Highest** 31 (0.924), 32 (0.924), 30 (0.908), 27 (0.907), 8 (0.907), 3 (0.903), 25 (0.900), 29 (0.898)
- **Lowest** 6 (0.698), 4 (0.686), 0 (0.621), 41 (0.595), 1 (0.578)

### `text-mean_smooth1`

- **Highest** 32 (0.971), 30 (0.967), 33 (0.967), 25 (0.966), 31 (0.964), 27 (0.963), 29 (0.960), 26 (0.959)
- **Lowest** 6 (0.744), 4 (0.743), 0 (0.631), 1 (0.595), 41 (0.590)

## Steps

Mean AUROC at each sampling step, averaged over all blocks.

### Raw

| Step | all-mean | text-mean |
| ---: | ---: | ---: |
| 0 | 0.681 | 0.718 |
| 1 | 0.738 | 0.794 |
| 2 | 0.786 | 0.838 |
| 3 | 0.827 | 0.874 |
| 4 | 0.861 | 0.904 |
| 5 | 0.879 | 0.910 |
| 6 | 0.887 | 0.917 |
| 7 | 0.888 | 0.922 |
| 8 | 0.884 | 0.915 |
| 9 | 0.881 | 0.910 |
| 10 | 0.877 | 0.903 |
| 11 | 0.875 | 0.903 |
| 12 | 0.875 | 0.906 |
| 13 | 0.876 | 0.904 |
| 14 | 0.873 | 0.902 |
| 15 | 0.871 | 0.897 |
| 16 | 0.871 | 0.896 |
| 17 | 0.870 | 0.895 |
| 18 | 0.870 | 0.894 |
| 19 | 0.869 | 0.900 |
| 20 | 0.869 | 0.899 |
| 21 | 0.868 | 0.896 |
| 22 | 0.862 | 0.890 |
| 23 | 0.861 | 0.877 |
| 24 | 0.851 | 0.857 |
| 25 | 0.849 | 0.870 |
| 26 | 0.846 | 0.871 |
| 27 | 0.826 | 0.869 |

### Smoothed

| Step | all-mean | text-mean |
| ---: | ---: | ---: |
| 0 | 0.838 | 0.852 |
| 1 | 0.893 | 0.908 |
| 2 | 0.922 | 0.934 |
| 3 | 0.937 | 0.949 |
| 4 | 0.945 | 0.959 |
| 5 | 0.950 | 0.957 |
| 6 | 0.950 | 0.958 |
| 7 | 0.948 | 0.961 |
| 8 | 0.942 | 0.953 |
| 9 | 0.935 | 0.945 |
| 10 | 0.928 | 0.933 |
| 11 | 0.923 | 0.932 |
| 12 | 0.923 | 0.936 |
| 13 | 0.922 | 0.933 |
| 14 | 0.919 | 0.931 |
| 15 | 0.915 | 0.925 |
| 16 | 0.915 | 0.923 |
| 17 | 0.913 | 0.922 |
| 18 | 0.912 | 0.920 |
| 19 | 0.910 | 0.927 |
| 20 | 0.910 | 0.926 |
| 21 | 0.907 | 0.923 |
| 22 | 0.898 | 0.915 |
| 23 | 0.895 | 0.901 |
| 24 | 0.885 | 0.879 |
| 25 | 0.881 | 0.895 |
| 26 | 0.879 | 0.895 |
| 27 | 0.854 | 0.893 |
