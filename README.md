# Do monocular depth meters lie when you zoom?

A [LearnOpenCV post](https://x.com/LearnOpenCV/status/2122752178540384547) reported that simulating 2× zoom made surfaces look roughly 46% closer to YOLO26n-depth across 654 NYU Depth V2 images. A separate [MapAnything post](https://x.com/dextune/status/2126488747156115612) raised a broader question: how much does a metric depth estimate depend on framing?

This repo tests that claim on a smaller, fixed-seed sample with a specific digital-crop protocol. It does not measure real rooms with a tape measure. The reference is the dataset's depth map, with its own sensor and preprocessing limitations.

**Write-up:** *Do monocular depth meters lie when you zoom?* (draft, not yet published) on [Tech in General](https://nandigamharikrishna.substack.com).

## Question

How much does digital cropping change the metric scale predicted by monocular depth models?

## Setup

The experiment compares three models on a fixed sample of indoor NYU validation images, using centered crops resized to the original frame. Details and settings are below.

## Results

The following values are rounded from [`results/summary.json`](results/summary.json); the underlying per-image measurements are in [`results/per_image.csv`](results/per_image.csv).

| Model | View | Mean scale bias | Paired zoom shift | AbsRel ↓ | δ1 ↑ | Median-scaled AbsRel ↓ | Median-scaled δ1 ↑ |
|---|---:|---:|---:|---:|---:|---:|---:|
| YOLO26n-depth | Full | 1.225 | 1.000 | 0.321 | 0.499 | 0.163 | 0.767 |
| YOLO26n-depth | 1.5× | 0.998 | 0.816 | 0.236 | 0.578 | 0.138 | 0.814 |
| YOLO26n-depth | 2× | 0.644 | 0.528 | 0.388 | 0.198 | 0.140 | 0.808 |
| YOLO26s-depth | Full | 0.972 | 1.000 | 0.202 | 0.640 | 0.155 | 0.779 |
| YOLO26s-depth | 1.5× | 0.782 | 0.803 | 0.264 | 0.380 | 0.131 | 0.831 |
| YOLO26s-depth | 2× | 0.551 | 0.574 | 0.453 | 0.105 | 0.137 | 0.821 |
| Depth Anything V2 Metric Small | Full | 1.174 | 1.000 | 0.221 | 0.655 | 0.106 | 0.882 |
| Depth Anything V2 Metric Small | 1.5× | 0.805 | 0.680 | 0.227 | 0.450 | 0.102 | 0.887 |
| Depth Anything V2 Metric Small | 2× | 0.607 | 0.516 | 0.399 | 0.121 | 0.124 | 0.846 |

![Mean per-image scale bias for three digital zoom levels](results/zoom_bias.png)

At 2×, the median paired scale shift was 0.528 for YOLO26n, 0.574 for YOLO26s, and 0.516 for Depth Anything. In this setup the typical relative scale bias therefore decreased markedly for all three. The 0.528 value is directionally consistent with the post's closer-depth observation, but it is not the same statistic or the same 654-image evaluation.

The 1.5× result is also useful: YOLO26n's average scale bias moved from 1.225 to 0.998 and its AbsRel improved from 0.321 to 0.236. The crop happened to reduce an existing average overestimate. A better number at one zoom does not demonstrate zoom invariance.

The full run completed in 788.7 seconds on a box CPU (8 vCPU, 4 threads used), no GPU. Software: Ultralytics 8.4.226, Transformers 5.25.1, PyTorch 2.15.0+cpu. A three-image pilot is stored in [`pilot/`](pilot/).

Raw measurements: [`results/summary.json`](results/summary.json) and [`results/per_image.csv`](results/per_image.csv) (1,800 per-image records). This repository does **not** include NYU RGB images, depth maps, `.npz` dumps, or an example visualization that would contain them, because the original dataset licence could not be verified. Only code, aggregate numbers, and the scale-bias chart derived from those numbers are shipped.

## Licences

The experiment code is MIT licensed; see [LICENSE](LICENSE). Model weights, NYU images, depth maps, and datasets are not redistributed.

### Models

- Ultralytics **YOLO26n-depth** and **YOLO26s-depth** (Ultralytics 8.4.226, [AGPL-3.0](https://github.com/ultralytics/ultralytics/blob/main/LICENSE); an enterprise license is also offered).
- [Depth Anything V2 Metric Indoor Small](https://huggingface.co/depth-anything/Depth-Anything-V2-Metric-Indoor-Small-hf), Transformers revision `8078d68a9c75a972131914f6afd0c1723be0da7f`. The Transformers card does not itself declare a license; the authors' corresponding [Hypersim Small checkpoint card](https://huggingface.co/depth-anything/Depth-Anything-V2-Metric-Hypersim-Small) declares Apache-2.0.

### Dataset

200 of the 654 validation images were sampled from the [Hugging Face NYU Depth V2 mirror](https://huggingface.co/datasets/sayakpaul/nyu_depth_v2), seed 42, revision `50579a0b591445f91bf7269b28611ad1cc6a05d2`. The mirror derives from FastDepth's preprocessed NYU data and tags its dataset card Apache-2.0. The [original NYU dataset page](https://cs.nyu.edu/~silberman/datasets/nyu_depth_v2.html) requests citation, but an explicit original-data license could not be verified there. Treat the material as research data and check underlying rights before reuse. The scenes are indoor Kinect captures, not a representative sample of every camera or environment.

**Do not commit or republish the images.** `run.py` will download the two validation shards itself when you reproduce the experiment.

## Protocol and metrics

For each image the script predicts depth for the full frame, a centered crop of approximately 1/1.5 of each dimension, and a centered crop of half each dimension. The RGB crop is resized back to the original dimensions with bilinear interpolation, and the corresponding ground-truth crop is resized with nearest-neighbor interpolation. The ground-truth distances do not change when the image is digitally enlarged. YOLO used `imgsz=768`; Depth Anything used its checkpoint's image processor. Pixels with ground-truth depth strictly between 0.1 and 10 meters were included.

For each image and view, **AbsRel** is the mean of `|prediction - ground truth| / ground truth`, and **δ1** is the fraction of valid pixels for which `max(prediction / ground truth, ground truth / prediction) < 1.25`. **Scale bias** is the median pixelwise `prediction / ground truth`. The table averages each per-image metric across images. **Zoom shift** is the median, across paired images, of each zoomed-view scale bias divided by its full-frame scale bias. A shift of 0.5 indicates half the relative scale bias; it is not a direct percentage change in the depth of every surface. Errors were also recomputed after multiplying each prediction by `median(GT) / median(prediction)` for that image and view. That uses ground truth and is an oracle diagnostic of shape, not a deployable correction.

## Reproduce

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

# CPU-only: reconstruct aggregate metrics from the committed CSV.
python aggregate.py results --check
python aggregate.py results > rebuilt_groups.json
python charts.py

# Ultralytics will fetch yolo26n-depth.pt and yolo26s-depth.pt if they are not
# already in the working directory. The NYU shards are downloaded to data/.
OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 VX_PILOT=0 VX_N=200 VX_OUT=results-local python run.py
```

`python charts.py` rebuilds `results/zoom_bias.png` from `results/summary.json`. It builds `results/example.png` only if the local run has written the corresponding `.npz` files; those files are not in this repository.

A three-image pilot can be run with `VX_PILOT=1 VX_OUT=pilot-local python run.py`. Inference runs on CPU, requires network access to fetch data and weights, and uses no paid API or external build tool. The reported package versions are recorded in the summary; PyTorch is unpinned because the reported build could not be verified here, so a newly installed version may produce different results. Run inference with a fresh output directory to preserve committed results.

## Repository layout

- `run.py`: data loading, inference, and metrics.
- `aggregate.py`: offline aggregation and comparison.
- `charts.py`: chart generation.
- `results/` and `pilot/`: measurements and summaries.

## Caveats

- The sample uses a single seed; no other seed was evaluated.
- A crop changes scene content as well as apparent focal length. Full-frame and crop metrics cover different pixels, so differences cannot be attributed solely to focal length.
- Image resizing also changes the inputs.
- These are indoor NYU images only, and the sample is 200 images, not the full validation set.
- Training or calibration overlap with the benchmark is not ruled out.
- No confidence intervals were calculated, and no claims about statistical significance or other cameras follow from this run.
- A single global adjustment estimated from ground truth here does not establish how to calibrate a new camera or unseen zoom setting.
- The original NYU licence is unclear; this repo ships no images.

This repository's experiment code is released under the MIT License. Ultralytics is AGPL-3.0; the depth models and NYU-derived data keep their own terms.
