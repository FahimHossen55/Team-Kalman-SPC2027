# BlockFormer: heart rate from RGB face video
Team Kalman (ID 29018), IEEE SP Cup 2027 FaceVitals, Round 1.

**Status:** this packaged code has only been syntax-checked. It has not been run yet. **The trained weights are not included in this release.** Before running `process_round1.py` or `tools/verify_parity.py`, place `F25_s42.pt` to `F25_s44.pt` and `F50_s42.pt` to `F50_s44.pt` in `weights/`.

## Install
```
pip install -r requirements.txt
```
The YuNet face detector (about 0.2 MB, OpenCV model zoo) is downloaded into `weights/` on first use. For offline use, place `face_detection_yunet_2023mar.onnx` there beforehand.

## Run
```
cd Round1_Baseline
python process_round1.py --video <UBFC1>/10-gt/vid.avi --gt <UBFC1>/10-gt/gtdump.xmp --subject UBFC1_10-gt
python process_round1.py --video <UBFC1>/10-gt/vid.avi --gt <UBFC1>/10-gt/gtdump.xmp --subject UBFC1_10-gt --condition lowlight
python process_round1.py --video <UBFC1>/10-gt/vid.avi --gt <UBFC1>/10-gt/gtdump.xmp --subject UBFC1_10-gt --condition qvga
```
- `--mode ensemble` (default): 6 models + Viterbi. It uses the whole recording, so it is **offline**.
- `--mode single`: one BlockFormer (`F50_s42`). Each estimate comes from 10 s clips processed in groups of 6.
- A live-camera (streaming) program is not included.

## Layout
| Path | Content |
|---|---|
| `Round1_Baseline/process_round1.py` | Round 1 entry point: video to `.mat`, MP4 and CSV files |
| `facevitals/face_worker.py` | Face detection, skin mask, 5x5 blocks, pixel-level degradations, multi-face tracker |
| `facevitals/extraction.py` | Runs the face pipeline |
| `facevitals/signals.py` | Block signals, reference labels, ITA, POS / CHROM |
| `facevitals/maps.py` | Input maps, SNR weights, training degradations |
| `facevitals/model.py` | BlockFormer (0.712 M parameters) |
| `facevitals/data.py` | Clip sampling |
| `facevitals/infer.py` | Prediction, Viterbi, ensemble |
| `facevitals/metrics.py` | MAE, RMSE, Pearson r, Bland-Altman |
| `facevitals/datasets.py`, `train.py` | Dataset readers, subject-grouped split, training |
| `tools/verify_parity.py` | Compares this code with the original experiment's predictions |
| `weights/` (not included) | `F25_s42-44.pt`, `F50_s42-44.pt` |

## Training
```
python train.py --data <datasets folder> --out runs
```
Needs a GPU. The datasets are not included. Training is random on a GPU, so a new run will not give identical weights.

## Brief discussion

**Method.** The face region is split into 25 skin blocks. BlockFormer runs one shared temporal network on every block, uses a transformer to weight the blocks by how reliable they are, and combines consecutive 10 s clips with a GRU. This lets it down-weight poor blocks without relying on one fixed forehead or cheek region.

**Robustness strategy.** Blocks with too few skin pixels are marked invalid and can be switched off, so the model can rely on the remaining parts of the face. During training, the block signals are randomly degraded to imitate conditions such as low light, low resolution, low frame rate and partial masking. The code can also apply some of these conditions to the video pixels for testing.

**Limitations.** The simulated conditions do not replace real recordings. The ensemble uses the whole recording and therefore works offline only. The system has not been tested on a Raspberry Pi or on a live camera stream.

## Relation to the experiments
This package is a cleaned port of the code of our G3 experiment; the face worker is unchanged. The experiment's ablations (other models, narrow library, skin-tone reweighting) and report figures are not included. Results are only comparable after `tools/verify_parity.py` passes.
