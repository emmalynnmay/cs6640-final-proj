# Final Project

CS 6640 - Artificial Neural Networks

Emma May

## Usage

Create virtual environment:

```
$(brew --prefix python@3.12)/bin/python3.12 -m venv .venv
```
or
```
python3 -m venv my_env
```

Activate virtual environment:

```
source .venv/bin/activate
```
or
```
source my_env/bin/activate
```

Install dependencies:

```
pip install -r requirements.txt
```

Run notebooks.

Deactivate virtual environment:

```
deactivate
```

## Train & Evaluate the Models

We are evaluating 9 models. There are three model seeds and three augmentation methods. We train a model for every combination. Train the models:
```
python train.py --method standard --seed 0 --epochs 200
python train.py --method standard --seed 1 --epochs 200
python train.py --method standard --seed 2 --epochs 200
python train.py --method mixup --seed 0 --epochs 200
python train.py --method mixup --seed 1 --epochs 200
python train.py --method mixup --seed 2 --epochs 200
python train.py --method cutmix --seed 0 --epochs 200
python train.py --method cutmix --seed 1 --epochs 200
python train.py --method cutmix --seed 2 --epochs 200
```

Evaluate all models:
```
python evaluate.py --runs_dir runs
```

The eval script can be run at any point in the model training process to update its record. Models that have already been evaluated will be skipped, and saved results will be loaded and applied to the calculation at the end.

## Other Helpful Commands
* Watch the GPU: `watch -n 1 nvidia-smi`
* Run training: `python train.py --name standard --seed 0 --epochs 200`
* Evaluate: `python evaluate.py --run runs/standard_seed0`
