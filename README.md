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

Run notebook.

Deactivate virtual environment:

```
deactivate
```

## Other Helpful Commands
* Watch the GPU: `watch -n 1 nvidia-smi`
* Run training: `python train.py --name standard --seed 0 --epochs 200`
* Evaluate: `python evaluate.py --run runs/standard_seed0`
