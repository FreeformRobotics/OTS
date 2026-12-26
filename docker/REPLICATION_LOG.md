---
venue: IROS
year: 2021
repo: FreeformRobotics__OTS
url: https://github.com/FreeformRobotics/OTS
commit: cbe3985
paper: "Object-to-Scene: Learning to Transfer Object Knowledge to Indoor Scene Recognition"
languages: Python
ros: none
upstream_docker: none
replication_files: Dockerfile, docker/fetch_data.sh, docker/prepare_data.py, docker/eval_ots.py, docker/device.py, docker/weights.sha256
base_image: python:3.8-slim-bookworm
gpu_required: "recommended (CPU: about 9 s per image with 3 cores)"
data: "downloaded: released weights (Google Drive, 235 MB), Places365 val_256 and file lists (MIT, 593 MB), SUN RGB-D and its toolbox (Princeton, 7.5 GB)"
demo: scene recognition with the released weights on the complete Places365-7, Places365-14 and SUN RGB-D (7 classes) test sets, accuracy vs Tables II, III and IV
run_command: "docker build -t osrr/freeformrobotics__ots:demo . && docker run --rm --init --user $(id -u):$(id -g) -v <data>:/data osrr/freeformrobotics__ots:demo bash docker/fetch_data.sh && docker run --rm --init --gpus all --shm-size=2g --user $(id -u):$(id -g) -v <data>:/data osrr/freeformrobotics__ots:demo"
result: success
result_detail: "accuracy, ours vs paper: Places365-7 91.00 vs 90.1 % (700 images), Places365-14 85.57 vs 85.9 % (1400), SUN RGB-D 71.88 vs 70.6 % (2077); unmodified main.py also gives 91.00 % on Places365-7"
fixes: "no dataset instructions -> test sets rebuilt from the official lists; no requirements file -> torch 1.8.1 and pinned packages (first CUDA 10.2, in this branch CUDA 11.1 for newer GPUs); no upstream file changed"
image_size: 4.6 GB (2.07 GB with CUDA 10.2)
build_minutes: 3
work_minutes: 87
date: "2026-12-26"
---

## Summary

OTS recognises indoor scenes from object features: a fixed ADE20K segmentation network gives one feature vector per
object class, and attention plus a strip depthwise convolution turn them into a scene class. The authors released
the weights behind the OTS rows of Tables II, III and IV. With them, on the complete public test images, all three
accuracies are within the tolerances written before the first run. No network was trained.

## Repository

Inference code only (`main.py`, `functions.py`, `models/`), class lists for the three test sets, a link to the
weights. No training script, no requirements file, no description of the datasets.

## Steps

1. **Weights.** The Drive folder is open and holds `encoder_epoch_20.pth`, `decoder_epoch_20.pth` (segmentation),
   `resnet50_7.pth.tar` (Table II; also Table III, since the paper tests SUN RGB-D with the 7-class model) and
   `resnet50_14.pth.tar` (Table IV, 85.9 %).
2. **Test images.** Places365: official validation images of the 7 and 14 classes, 100 per class. The paper says only
   "test data from the target 7 classes"; its Table II lists whole percentages per class, which agrees with 100 images
   per class. SUN RGB-D: official test split (`allsplit.mat`, 5050 images), keeping those whose `scene.txt` is
   exactly one of the 7 class names (2077).
3. **Criterion**, written before any run: overall top-1 accuracy within 1.0 point of the paper on Places365-7 and -14,
   within 2.0 points on SUN RGB-D (wider because the paper does not list its images). The paper does not give the
   Places365 image size; the 256 x 256 version was chosen in advance.
4. **Image.** The first build on `python:3.8-slim-bullseye` failed (HTTP 404 from the Debian security archive);
   the bookworm variant works.
5. **Run of the unmodified `main.py`** on Places365-7: 91.00 %.
6. **Run with `docker/eval_ots.py`**, which uses the authors' `main` class and the same loop, and also saves each
   prediction. It ran in turns of 19 minutes, continuing from the saved file.
7. **Checks.** The label is the folder name and is only compared after the prediction. All scene-network tensors load.
   In the segmentation network the only missing keys are batch-norm counters, and the only unexpected ones are the
   deep-supervision head, not used at test time. The accuracies were recomputed from the CSV files with separate code.

## Result

| Test set | Images | Ours, overall | Ours, class mean | Paper |
| --- | --- | --- | --- | --- |
| Places365-7 (Table II) | 700 | 91.00 % | 91.00 % | 90.1 % |
| Places365-14 (Table IV) | 1400 | 85.57 % | 85.57 % | 85.9 % |
| SUN RGB-D, 7 classes (Table III) | 2077 | 71.88 % | 70.05 % | 70.6 % |

Per class on Places365-7 (%):

| | Bathroom | Bedroom | Corridor | Dining room | Kitchen | Living room | Office |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Ours | 93 | 98 | 95 | 88 | 92 | 80 | 91 |
| Paper | 92 | 97 | 95 | 88 | 92 | 79 | 88 |

```
[demo] places7: accuracy 91.00 % (637/700), mean class accuracy 91.00 %, paper Table II 90.1 % +-1.0: ok
[demo] places14: accuracy 85.57 % (1198/1400), mean class accuracy 85.57 %, paper Table IV 85.9 % +-1.0: ok
[demo] sun: accuracy 71.88 % (1493/2077), mean class accuracy 70.05 %, paper Table III 70.6 % +-2.0: ok
[demo] RESULT: PASS (places7 places14 sun)
```

About 0.9 s per image on a Quadro P3000 (6 GB; 2.5 GB used).

## How to reproduce

```
git clone -b osrr-replication https://github.com/OpenSourceRoboticsRepos/FreeformRobotics__OTS.git
cd FreeformRobotics__OTS
docker build -t osrr/freeformrobotics__ots:demo .
mkdir -p <data>
docker run --rm --init --user "$(id -u):$(id -g)" -v <data>:/data osrr/freeformrobotics__ots:demo bash docker/fetch_data.sh
docker run --rm --init --gpus all --shm-size=2g --user "$(id -u):$(id -g)" -v <data>:/data osrr/freeformrobotics__ots:demo
```

The last command takes about 65 minutes on the GPU above. `SETS="places7"` runs one set (10 minutes);
`TIME_LIMIT=<seconds>` stops early and the next run continues.

The commands above use the first version of the image (CUDA 10.2). For the files of this branch, see the header of
the `Dockerfile`.

## Limitations / notes

- Only the OTS rows were tested. The baselines and the ablations (Tables V to IX) have no released weights.
- Places365-7 is 0.9 points above the paper, close to the 1.0 tolerance. The test images do not explain it (see
  the test of this branch). The cause is not known.
- The paper does not give the number of SUN RGB-D images. The test of this branch confirms the selection.
- The weights may have been chosen on the same Places365 validation images; the paper does not describe a separate
  validation set.
- `main.py` reshapes the 150 x 1024 feature array to 1024 x 150 without transposing it. The released weights work
  with this layout, so it was left as is.

## Test of this branch (2026-12-26)

Repeated on a second computer with an RTX 3090 (24 GB), containers limited to 3 CPU cores and 24 GB of memory.
All data were downloaded again.

**Changes to the first version**

- PyTorch 1.8.1 from the CUDA 11.1 package instead of the CUDA 10.2 one. The first image stops on the RTX 3090:
  `RuntimeError: CUDA error: no kernel image is available for execution on the device`. The new package has kernels
  for Maxwell to Ampere GPUs; it was tested on the RTX 3090 only.
- `docker/device.py`: without a GPU, `.cuda()` does nothing and the weights are loaded to the CPU. The unmodified
  `main.py` needs CUDA; the first line that stops is `functions.py` line 101 (`segmentation_module.cuda()`).
- `docker/fetch_data.sh` continues when a server closes the connection. This happened once during the SUN RGB-D
  download.
- Options `EVERY` (every n-th image, no verdict) and `DEVICE`. The criteria are unchanged.

**Results**

```
[demo] the network runs on the GPU: NVIDIA GeForce RTX 3090, torch 1.8.1+cu111
[demo] places7: accuracy 91.00 % (637/700), mean class accuracy 91.00 %, paper Table II 90.1 % +-1.0: ok
[demo] places14: accuracy 85.57 % (1198/1400), mean class accuracy 85.57 %, paper Table IV 85.9 % +-1.0: ok
[demo] sun: accuracy 71.88 % (1493/2077), mean class accuracy 70.05 %, paper Table III 70.6 % +-2.0: ok
[demo] for information, places14 plus the 100 'bedchamber' images as bedrooms: 85.93 % (1289/1500)
[demo] RESULT: PASS (places7 places14 sun)
```

- The numbers of correct images are the same as on the Quadro P3000, and also those of each Places365-7 class. The
  single predictions of the two computers were not compared.
- Unmodified `main.py` on Places365-7, RTX 3090: 91.00 % (700 images).
- About 0.3 to 0.4 s per image, 25 minutes for everything (measured in two parts).
- CPU (3 cores): every 50th image of each set, 84 images. All predictions are the same as on the GPU, and the scores
  differ by 0.003 at most. About 9 to 13 s per image.

**Are the test images those of the paper?** The paper gives neither the number of images nor their size. Checked
after the first run, so nothing below changed a criterion:

- The 16 images of Fig. 7 of the paper (extracted from the arXiv PDF) are images of the official Places365
  validation set in the 256 x 256 version (mean difference at most 0.3 of 255 grey levels, from the recompression).
- For 15 of these 16 images the released weights give the same wrong scene as printed in the figure. For the other
  one (`Places365_val_00001911`, dining room, "office" in the figure) the 7-class weights give living room and the
  14-class weights home theater. The figure does not say which model was used, so either was accepted; for
  three images that both models can classify, only the 7-class weights give the printed scene.
- FreeformRobotics/BORM, a repository of some of the same authors for the same three test sets, has lists of image
  names (`object_information/*.json`). Its Places365-7 validation list is identical to ours. Its SUN RGB-D list has
  2077 images with the same number in each class as ours (293, 526, 151, 92, 266, 250, 499); the names differ, so
  the images themselves could not be compared.
- Its Places365-14 validation list has our 1400 images and 100 more in the bedroom folder, from the official class
  `bedchamber`. With them the accuracy is 85.93 %, and the paper has 85.9 %.

**More checks, only for information**

- SUN RGB-D images resized to 256 x 256 before the test, every 4th image: 74.4 % (387 of 520). The original files of
  the same 520 images give 73.3 % (381). The image size therefore does not explain the difference from the paper.
- `trigger = False` in `main.py` (the slower feature aggregation): the same 700 predictions on Places365-7.
- The 150 x 1024 array transposed before `view(1,1024,150,1)`: 15.7 % on Places365-7 (110 of 700). The released
  weights were therefore trained with the array as it is reshaped in `main.py`.
