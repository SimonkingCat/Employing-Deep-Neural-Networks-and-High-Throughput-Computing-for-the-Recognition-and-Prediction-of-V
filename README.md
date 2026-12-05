# Vein-Like Structure Recognition and Prediction with Deep Neural Networks

Code and data for the paper:

> **Employing Deep Neural Networks and High-Throughput Computing for the Recognition and Prediction of Vein-Like Structures**
> Junbo Niu and co-authors. *Advanced Intelligent Systems*, 2024.
> DOI: [10.1002/aisy.202400260](https://doi.org/10.1002/aisy.202400260)

The project recognizes vein-like microstructures in nitrided steel from
micrographs with a convolutional neural network (CNN), and predicts the
cementite content with a multilayer perceptron (MLP) trained on composition
data (EPMA C/N profiles) and high-throughput thermodynamic calculations.

## Repository layout

| Path | Contents |
| --- | --- |
| `CNN_training.py` | Trains the CNN segmentation model on labelled micrograph crops |
| `CNN_predicton.py` | Applies the trained CNN to new micrograph crops |
| `MLP_pytorch.py` | Trains the MLP that predicts the actual cementite fraction |
| `CNN_training/png_cut/` | Cropped micrographs used as CNN input |
| `CNN_training/scr/` | Hand-labelled masks (training targets) |
| `CNN_training/pug_cut_results/` | Segmentation results from the CNN |
| `DNN_training/input.csv` | MLP training table (time, depth, C and N content, calculated and measured cementite) |
| `C,N_EPMA/` | EPMA carbon and nitrogen depth profiles for three nitriding conditions |

## Requirements

Python 3.8 or newer, with the packages in `requirements.txt`:

```bash
pip install -r requirements.txt
```

A CUDA GPU is optional; the scripts fall back to the CPU.

## Running the scripts

All paths are relative to the repository, so the scripts run from any folder:

```bash
python CNN_training.py    # trains the CNN on CNN_training/png_cut + CNN_training/scr, saves model/model.pt
python CNN_predicton.py   # segments every crop in CNN_training/png_cut, writes results/
python MLP_pytorch.py     # trains the MLP on DNN_training/input.csv, writes pic_remove/ and model_1.pth
```

`MLP_pytorch.py` uses `input_remove.csv` (the filtered table from the paper) if you
place it in the repository root, and otherwise the full `DNN_training/input.csv`.

## Citation

If you use this code or data, please cite the paper above
(DOI: [10.1002/aisy.202400260](https://doi.org/10.1002/aisy.202400260)).

## Contact

Junbo Niu, School of Materials Science and Engineering, Nanyang Technological
University. Homepage: <https://simonkingcat.github.io/>
