# HashMod NFFBanks IDR: photos to 3D surfaces

Neural surface reconstruction from photos, with input encodings that capture high-frequency detail. The project extends
[IDR](https://github.com/lioryariv/idr) with multi-resolution hash grids, Neural Fourier Filter Banks (NFFB) and a style-modulated
NFFB, and adds an app window. It is part of my diploma thesis.

<p align="center">
  <img width="100%" src="media/app.gif" alt="The app training Neural Fourier Filter Banks on 11 photos of a figure: the 3D surface, loss curve and render update live"/>
</p>

## Install
Runs on AMD, NVIDIA or CPU. Install [PyTorch](https://pytorch.org/get-started/locally/) for your hardware first, then:
```
python -m venv --system-site-packages .venv
.venv\Scripts\activate
pip install -r requirements-local.txt
```
**Add photos** also needs the [mask model](https://github.com/danielgatis/rembg/releases/download/v0.0.0/BiRefNet-general-bb_swin_v1_tiny-epoch_232.onnx)
(224 MB) in `models/`. Check its licence before distributing it.

Prefer Docker with an NVIDIA GPU? See [DOCKER_SETUP.md](.docker/DOCKER_SETUP.md).

## Use the app
```
python code/app/main.py
```
1. **Add photos**: pick a folder with photos of one object. The app scales them, finds the camera positions and cuts out the object.
   Your folder is never changed. 30 to 60 sharp, overlapping photos from all sides work best.
2. **Start training**: choose a method and quality, and watch the surface take shape.
3. **Export mesh**: save the surface as PLY.

**Open scene folder** loads a scene that already has `image/`, `mask/` and `cameras.npz` ([format](DATA_CONVENTION.md)).

## Methods
| Method | Config folder | Hardware |
|---|---|---|
| Neural Fourier Filter Banks | `FFB` | any |
| Style-modulated NFFB | `FFB_StyleMod` | any |
| Hash grid | `MultiResHashPointsAndViewDirs`, `MultiResHashPointsPosencViews` | any |
| Fourier features | `FourierFeatures` | any |
| Positional encoding (original IDR) | `PosEnc` | any |
| CUDA hash grids and NFFB | `FFB_TCNN`, `HashGrid_TCNN_PointsAndViewDirs`, `CUDA_HashGrid`, `PermutohedralEncoder` | NVIDIA |

**NFFB** splits the input by space (hash grid) and frequency (Fourier features):
<p align="center"><img width="80%" src="media/architectures/NFFBNetArchitecture.png"/></p>

| NFFB | Style-modulated NFFB | Appearance transfer |
|:---:|:---:|:---:|
| <img width="240" src="media/nffb/skull.gif"/> | <img width="240" src="media/stylemodnffb/skull.gif"/> | <img width="240" src="media/transferred_appearance/skull-rabbit.gif"/> |

The same view of a figure, rendered (top) and as a surface (bottom), after 900 training steps on 9 photos. The photo on the left was kept
out of training. "NFFB before" is the original NFFB with the app's earlier settings, and "NFFB now" is the wavelet version the app uses now:
<p align="center"><img width="100%" src="media/scan0-comparison.png" alt="A held-back photo next to NFFB before and now, style modulation, hash grid and positional encoding"/></p>

More results are in [media](media).

## Command line
Get the DTU scans with `bash data/download_data.sh`, then from `code/`:
```
# train (or use --data_dir PATH for any scene folder)
python training/exp_runner.py --conf confs/embedder_conf_var/FFB/dtu_fixed_cameras.conf --scan_id 65

# export the mesh, and score the renders
python evaluation/eval.py --conf confs/embedder_conf_var/FFB/dtu_fixed_cameras.conf --scan_id 65 --eval_rendering

# put one scan's appearance on another scan's geometry
python evaluation/eval_disentanglement.py --conf confs/embedder_conf_var/FFB_StyleMod/dtu_fixed_cameras.conf --geometry_id 114 --appearance_id 65
```
- To also optimise noisy cameras, use `dtu_trained_cameras.conf` with `--train_cameras`, and `--eval_cameras` when evaluating.
- The best working GPU is used. Choose one with `--gpu 0`, or `--gpu cpu`.
- `code/scripts/run_training_failsafe` (`.sh` or `.ps1`) restarts training after a crash.
- `pytest code/tests` runs the tests.

Some `model` and `train` settings are off in the thesis configs, so that their results stay reproducible. The app turns them on:
- `model.nffb_wavelets`: NFFB and its style-modulated version work as a wavelet decomposition.
- `model.hash_interpolation`: blends between hash grid cells.
- `model.encode_points_for_colour`: gives the colour network its own point encoding.
- `train.surface_points_weight`: pulls the surface onto the points measured by Add photos.
- `train.grid_lr_factor` and `train.schedule_steps`: train the grids faster, and fit the learning schedule to the run length.

## References
- Yariv et al., [Multiview Neural Surface Reconstruction by Disentangling Geometry and Appearance](https://arxiv.org/abs/2003.09852), NeurIPS 2020
- Müller et al., [Instant Neural Graphics Primitives with a Multiresolution Hash Encoding](https://nvlabs.github.io/instant-ngp/), ACM Trans. Graph. 2022
- Wu, Jin and Yi, [Neural Fourier Filter Bank](https://arxiv.org/abs/2212.01735), 2022

[MIT License](LICENSE)
