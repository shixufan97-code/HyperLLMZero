# LongKou dataset placement

Raw dataset files are not included. Obtain the original WHU-Hi-LongKou release from its provider and follow the dataset's redistribution and usage terms.

Expected paths relative to this repository root:

```text
DATA/WHU-Hi/Matlab_data_format/WHU-Hi-LongKou/WHU_Hi_LongKou.mat
DATA/WHU-Hi/Matlab_data_format/WHU-Hi-LongKou/WHU_Hi_LongKou_gt.mat
```

The scene uses 270 spectral bands, nine labeled classes, and background label zero. Do not substitute official prepackaged sample splits: the experiment generates its own globally stratified seed-42 center-pixel split. Reference indices and input-file SHA-256 hashes are under `reproducibility/`.

Run `python scripts/check_inputs.py` after placing the data. This folder is ignored by Git except for this instruction file; do not upload raw data through the web interface either.
