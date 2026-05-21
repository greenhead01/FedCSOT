# FedCSOT

Code implementation for model-heterogeneous personalized federated learning via channel semantic optimal transport.

## Repository Structure

```text
FedCSOT/
  README.md
  LICENSE
  requirements.txt
  .gitignore

  fedcsot/
    __init__.py
    FedCSOT.py
    dataset.py
    utils.py
    node.py
    models.py

  data/
    .gitkeep
```

The main entry file is:

```text
fedcsot/FedCSOT.py
```

## Requirements

Install dependencies with:

```bash
pip install -r requirements.txt
```

Main dependencies include:

```text
torch>=1.4.0
torchvision>=0.5.0
numpy>=1.18.2
matplotlib>=3.2.1
scikit-learn>=0.24.0
seaborn>=0.11.1
tqdm>=4.45.0
```

## Datasets

Datasets are not included in this repository. Please download them from the official sources:

- CIFAR-10 / CIFAR-100: https://www.cs.toronto.edu/~kriz/cifar.html
- Tiny-ImageNet-200: http://cs231n.stanford.edu/tiny-imagenet-200.zip

Expected local data structure:

```text
FedCSOT/
  data/
    cifar-10-batches-py/
    cifar-100-python/
    tiny-imagenet-200/
```

When running experiments, specify the dataset root with `--data-path`.

## Running

```bash
python fedcsot/FedCSOT.py \
  --data-name cifar100 \
  --data-path ./data \
  --num-nodes 100 \
  --fraction 1.0 \
  --num-rounds 500 \
  --batch-size 64 \
  --model-names resnet18 mobilenetv2 shufflenetv2 squeezenet
```

## Arguments

```text
--data-name              Dataset name: cifar10, cifar100, or tinyimagenet
--data-path              Root path of datasets
--num-nodes              Number of federated clients
--fraction               Fraction of participating clients per round
--num-rounds             Number of communication rounds
--epochs                 Number of local training epochs
--batch-size             Local training batch size
--lr                     Initial learning rate
--lr-min                 Minimum learning rate
--model-names            Heterogeneous model architectures
--dirichlet-alpha        Dirichlet distribution parameter
```

## License

This project is released for academic research purposes.
