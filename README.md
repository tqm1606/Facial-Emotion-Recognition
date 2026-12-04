# Facial Emotion Recognition — Lab 2

A real-time facial expression recognition project with two models: **M1, a custom-designed convolutional neural network (CNN)**, and **M2, ImageNet-pretrained MobileNetV2 adapted through transfer learning**. The application detects faces and classifies them into seven expression classes: Angry, Disgust, Fear, Happy, Sad, Surprise, and Neutral.

The project supports webcam, phone camera stream, video, and still-image input. It includes a training and evaluation notebook, model checkpoints, and experiment summaries.

## Models

- **M1 — Custom CNN:** a convolutional neural network designed for this project.
- **M2 — MobileNetV2:** an ImageNet-pretrained MobileNetV2 adapted to the seven-class expression task through transfer learning.

## Installation

Python 3.11 or 3.12 is recommended. Create and activate a virtual environment, install a PyTorch build suited to your hardware using the [official PyTorch installation guide](https://pytorch.org/get-started/locally/), then install the remaining dependencies:

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

## Run the demo

The default camera source in `config.yaml` is `0`, which selects the computer's default webcam. Choose a model with `--model cnn` or `--model transfer`:

```powershell
# Laptop webcam
python src/app.py --source 0 --model transfer

# Video file
python src/app.py --source video.mp4 --model cnn

# Still image
python src/app.py --source test.jpg --model transfer
```

### Use a phone camera

Connect the phone and computer to the same Wi-Fi network, start a camera-streaming app on the phone, and use the stream URL provided by that app:

```powershell
python src/app.py --source "http://<camera-ip>:8080/video" --model transfer
```

You can also set `camera.source` in `config.yaml` to `0` or to a stream URL. Configure the address provided by your camera app; stream addresses vary by device and network.

During the demo, press `1` or `2` to switch models, `s` to save a screenshot under `outputs/`, and `q` to quit.

## Training and evaluation

Open `notebooks/train.ipynb` and run the cells in order, using `notebooks/` as the notebook working directory so its relative paths resolve correctly. The notebook reads dataset settings from `config.yaml`, downloads datasets through KaggleHub when necessary, and writes checkpoints to `weights/` and evaluation summaries to `outputs/`. Dataset downloads require network access and any access permissions required by the configured Kaggle datasets.

The included checkpoints are `weights/cnn.pt` for M1 and `weights/transfer.pt` for M2.

### Capture labeled samples

Use `src/collect.py` to capture face crops and label them by expression. Samples are organized by subject and expression under `data_collected/`:

```powershell
python src/collect.py --person subject_01 --source 0
```

## Repository contents

- `config.yaml` — camera source, model checkpoints, face detector, and dataset configuration.
- `notebooks/train.ipynb` — training workflow, evaluation results, and charts.
- `src/` — application, data collection, face detection, model definitions, and prediction utilities.
- `weights/` — trained PyTorch checkpoints for M1 and M2.
- `outputs/` — aggregate charts and evaluation results.

## Notes

This is an academic Lab 2 project. Metrics can vary with dataset versions, hardware, and training settings. Re-run evaluation when changing datasets or checkpoints, and assess performance on a separate, representative test set.
