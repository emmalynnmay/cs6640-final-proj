# Final Project

CS 6640 - Artificial Neural Networks

Emma May

## Repository Structure
* `/results`: Holds results from my experimentation, including generated tables and figures.
* `/runs`: Holds raw data results from my experimentation.
* `analysis.py`: Turns runs/all_cifar10c_results.csv (made by evaluate.py) into tables and figures.
* `misc.ipynb`: Mixed use Jupyter notebook. 
    * Extracts datasets to prepare for use.
    * Verifies that CIFAR-10 and CIFAR-10-C agree on labels.
    * Shows examples of CIFAR-10-C corruptions.
    * Verifies Pytorch is running on a GPU, as expected. This is important to make training times feasible (they still take a long time).
    * Displays the generated figures and tables after result analysis.
* `evaluate.py`: Evaluates trained models on clean CIFAR-10 and on CIFAR-10-C (15 corruptions x 5 severities).
* `train.py`: Trains ResNet-18 from scratch on CIFAR-10 with three augmentation methods.

## Setup

Create a virtual environment:

```
python3 -m venv my_env
```

Activate your virtual environment:

```
source my_env/bin/activate
```

Install dependencies:

```
pip3 install -r requirements.txt
```

Download the datasets (may take a long time):
* [CIFAR-10](https://cave.cs.toronto.edu/kriz/cifar.html)
* [CIFAR-10-C](https://zenodo.org/records/2535967)

Make sure you put them in a `/data` directory.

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

Note that it may take a very long time to train the models, especially if you are not running on a good GPU.

Evaluate all models:
```
python evaluate.py --runs_dir runs
```

The eval script can be run at any point in the model training process to update its record. Models that have already been evaluated will be skipped, and saved results will be loaded and applied to the calculation at the end.

Generate figures and tables for analysis:
```
python analysis.py --results runs/all_cifar10c_results.csv --out_dir results
```

## Other Helpful Commands
* Watch the GPU (on my PC, at least): `watch -n 1 nvidia-smi`
