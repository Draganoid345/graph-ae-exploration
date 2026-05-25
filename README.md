# Exploring Autoencoder Architectures for Self-Supervised Graph-Based Network Intrusion Detection

**Important**

This repository is a fork of https://github.com/lorenzo9uerra/GraphIDS, diverging at commit `079814c432a4e94813ddf55fc7a22f1f0b21c992`

Citation of the reference GraphIDS paper.

```bibtex
@inproceedings{guerra2025selfsupervised,
  author = {Guerra, Lorenzo and Chapuis, Thomas and Duc, Guillaume and Mozharovskyi, Pavlo and Nguyen, Van-Tam},
  booktitle = {Advances in Neural Information Processing Systems},
  pages = {109471--109501},
  publisher = {Curran Associates, Inc.},
  title = {Self-Supervised Learning of Graph Representations for Network Intrusion Detection},
  url = {https://proceedings.neurips.cc/paper_files/paper/2025/file/9ddb13ae9150f99298065d889f951014-Paper-Conference.pdf},
  volume = {38},
  year = {2025}
}
```

#

## Requirements

### Installation

This project uses [uv](https://docs.astral.sh/uv/) for project management.

Sync the project dependencies:

```bash
uv sync
```

This will create a virtual environment and install all dependencies specified in `pyproject.toml`.

**Note:** The project is configured for CUDA 12.8. If you need a different CUDA version, modify the `[tool.uv.index]` URL in `pyproject.toml`.

### Datasets

The datasets can be downloaded from this website: https://staff.itee.uq.edu.au/marius/NIDS_datasets/

## Quick Start

Once you have installed the dependencies and downloaded a dataset, you can train GraphIDS with:

```bash
uv run main.py --data_dir data/ --config configs/NF-UNSW-NB15-v3.yaml
```

This will train the model on the NF-UNSW-NB15-v3 dataset and automatically evaluate it after training.

## Training

### Experiment Tracking

We use Weights & Biases for experiment tracking. W&B is set to offline mode by default—no login is required, and all logs are stored locally. To enable online mode, pass the `--wandb` flag.

### Running Training

To train GraphIDS, run this command:

```bash
uv run main.py --data_dir <data_dir> --config configs/<dataset_name>.yaml
```

`<data_dir>` should point to the directory containing all the datasets. The code expects the directory structure found in the zip files (i.e., each CSV file should be located at `<data_dir>/<dataset_name>/<dataset_name>.csv`). For example, for the following directory structure:

```
data/
└── NF-UNSW-NB15-v3
    ├── FurtherInformation.txt
    ├── NF-UNSW-NB15-v3.csv
    ├── NetFlow_v3_Features.csv
    ├── bag-info.txt
    ├── bagit.txt
    ├── manifest-sha1.txt
    └── tagmanifest-sha1.txt
configs/
└── NF-UNSW-NB15-v3.yaml
```

You should run:

```bash
uv run main.py --data_dir data/ --config configs/NF-UNSW-NB15-v3.yaml
```

To specify different training parameters, you can either modify the configuration file in the `configs/` directory, or provide all parameters using command-line arguments. The full list of possible arguments can be accessed by running the command:

```bash
uv run main.py --help
```

## Evaluation

By running the command above, the model would also be evaluated after training. However, to only evaluate the model from a saved checkpoint, run the following command:

```bash
uv run main.py --data_dir <data_dir> --config configs/<dataset_name>.yaml --checkpoint checkpoints/GraphIDS_<dataset_name>_<seed>.ckpt --test
```

To inspect how many serialized model parameters are stored in a checkpoint, run:

```bash
uv run utils/count_params.py checkpoints/GraphIDS_<dataset_name>_<seed>.ckpt --by-module
```

This reads the checkpoint directly and reports the total serialized tensor count plus an optional top-level module breakdown.

## License

All original components of this repository are licensed under the [Apache License 2.0](./LICENSE). Third-party components are used in compliance with their respective licenses.
