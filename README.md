# AgroVision AI

A Flask application for screening tomato, potato and bell pepper leaf images using a MobileNetV2 classifier. The interface shows a predicted class, model confidence and general care guidance.

## Setup

Use Python 3.12 for the pinned TensorFlow version. On Windows PowerShell, run the following from the project directory.

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

If the Python launcher does not list Python 3.12, use the full path to your Python 3.12 executable to create the environment.

## Train

The project already contains `dataset/train` and `dataset/val`. Train using those folders.

```powershell
.\.venv\Scripts\python.exe train_model.py
```

Training downloads ImageNet weights on first use. Use `--weights none` to train without downloading them. Training a frozen, randomly initialized backbone is mainly useful for checking the workflow. Use `--help` to see the available training options.

The trained model, class labels and training history are saved under `models/`. Keep the model and labels together. Training overwrites the corresponding output files.

If you need to create a new split, choose a fresh output folder. The script copies images and refuses to replace existing train or validation folders.

```powershell
.\.venv\Scripts\python.exe split_dataset.py --source dataset --output new_split
.\.venv\Scripts\python.exe train_model.py --dataset new_split
```

## Run

```powershell
.\.venv\Scripts\python.exe app.py
```

Open the local address printed by Flask. The app can start before training, but prediction requires the model and class labels.

## Tests

```powershell
.\.venv\Scripts\python.exe -m unittest discover -s tests
```

The tests cover splitting, API responses and guidance without training a model.

## Notes

The classifier is limited to its training classes and can make mistakes on unfamiliar plants or conditions. Confidence is a model score and does not establish a diagnosis. Confirm symptoms with a local agricultural specialist before choosing treatment.
