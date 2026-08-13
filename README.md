# Anonymous code release

This is the code that accompanies a double-blind manuscript on residual-diffusion
downscaling of precipitation over the UK. Names, affiliations and funding are
omitted until after review.

The learned model has two stages: a nested U-Net that predicts a high-resolution
mean field, then an EDM residual diffusion step (t-EDM, ν = 5 in the paper).
Radar (NIMROD) is the target; a convection-permitting NWP run is included as a
baseline in the verification tools.

## Install

```text
python >= 3.9
pytorch          (GPU recommended)
numpy scipy matplotlib h5py netCDF4 pyproj cartopy tqdm
```

```bash
pip install numpy scipy matplotlib h5py netCDF4 pyproj cartopy tqdm
# install a PyTorch build that matches your CUDA toolkit
```

Weights and HDF5/NetCDF inputs are not shipped. Every tool takes explicit paths.

## How the repo is organised

```text
downscale/              importable library
  models.py             NestedUNet + ResidualEDM + EDM sampler
  losses.py             regression objective
  data.py               HDF5 reader
  infer.py              checkpoint load + sampling
  io.py                 OSGB helpers and NWP readers
  metrics/              FSS, SAL, RAPSD, reliability, Wasserstein
tools/                  command-line entry points
```

From the repository root:

```bash
python tools/eval_fss.py --help
python tools/eval_sal.py --help
python tools/draw_cases.py --help
```

If you invoke a script from another working directory, add the repo root to
`PYTHONPATH`.

## Verification

| What | Command |
| --- | --- |
| Fractions Skill Score | `python tools/eval_fss.py --checkpoint ... --regression_checkpoint ... --data_dir ...` |
| SAL | `python tools/eval_sal.py --checkpoint ... --regression_checkpoint ... --data_dir ...` |
| CRPS | `python tools/eval_crps.py ...` |
| RAPSD | `python tools/eval_rapsd.py --method precipdiff ...` |
| Neighbourhood reliability | `python tools/eval_reliability.py --method precipdiff ...` |
| Wasserstein / LPIPS | `python tools/eval_wasserstein.py ...` |

`--method` accepts `unetpp` (regression only), `precipdiff` (two-stage), `ukv`, or `nimrod` where relevant.

## Figures

```bash
python tools/fig_composite.py --device cuda --stat sum --save_npy
python tools/draw_composite.py --results_dir /path/to/npz --output_dir ./paper_figures

python tools/fig_histogram.py --test_data_dir /path/to/hdf5 --output_dir ./hist
python tools/draw_histogram.py --data_dir ./hist --output intensity.png

python tools/draw_cases.py \
  --diffusion_checkpoint /path/to/best_diffusion.pth \
  --regression_checkpoint /path/to/best_regression.pth \
  --data_dir /path/to/hdf5 \
  --timestamp YYYYMMDD_HHMM \
  --output_dir ./panels
```

## Paper settings

Regression: λ_H = 1.0, λ_z = 0.1, λ_l = 0.3, Huber δ = 1.0, depth 3, 48 base channels.  
Sampler: σ_max ≈ 80, σ_min ≈ 0.002, ρ = 7.
