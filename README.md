# ML-SPC5003: Machine Learning coding repository

Four machine-learning models (linear regression, logistic regression, a multi-layer perceptron and a convolutional neural network), each trained with gradient descent on its own synthetic dataset, plus the completed tutorial notebooks.

## Repository structure

```
ML-SPC5003/
├── README.md                 <- this file: how to run everything
├── summary.md                <- results and discussion of the four models
├── requirements.txt          <- Python packages needed
├── utils.py                  <- helper functions shared by the four model notebooks
├── coding_repo_summary.md    <- Tutorial 1-6 Topics/Viva Prep   
├── models/
│   ├── 01_linear_regression.ipynb
│   ├── 02_logistic_regression.ipynb
│   ├── 03_mlp.ipynb
│   └── 04_cnn.ipynb
└── tutorials/
    ├── Tutorial_1_Clean.ipynb ... Tutorial_10_Clean.ipynb   
    ├── data.csv                      <- data used by Tutorial 1
    └── responses_week1_real.csv      <- data used by the Tutorial 1 technical task
```

## Installation

You need Python 3.10 or newer.

```bash
git clone <your-repository-url>
cd ML-SPC5003
python -m venv .venv
source .venv/bin/activate          # Windows PowerShell: .venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

Dependencies: `numpy`, `pandas`, `matplotlib`, `seaborn` (Tutorial 1 only), `torch` (CNN notebook and Tutorials 7-10), `jupyter`.
The linear regression, logistic regression and MLP notebooks use only NumPy and matplotlib.

## How to run each model

No dataset needs downloading as every model generates its own synthetic data inside the notebook. Start Jupyter from the repository root and open a notebook in `models/`:

```bash
jupyter lab
```

Then choose *Kernel > Restart & Run All*. Each notebook runs independently (they only share `utils.py`, which the first cell imports from the folder above). Each takes under a minute on a laptop CPU.

| Notebook | Task | Data generated | Model | Cost / optimiser |
|---|---|---|---|---|
| `01_linear_regression.ipynb` | predict house price (regression) | 3 features: floor area, age, distance to centre | `LinearRegressionGD` (NumPy) | MSE, full-batch gradient descent |
| `02_logistic_regression.ipynb` | predict customer churn (binary classification) | 3 features: usage hours, support calls, contract months | `LogisticRegressionGD` (NumPy) | binary cross-entropy, full-batch gradient descent |
| `03_mlp.ipynb` | classify points on an inner vs outer ring | 2 features: x1, x2 | `MLP` (NumPy, own backpropagation) | binary cross-entropy, mini-batch gradient descent |
| `04_cnn.ipynb` | classify 16x16 images as square / circle / triangle | 256 pixel values per image | `ShapeCNN` (PyTorch) | cross-entropy, mini-batch Adam |

## How the code works (the same workflow in every notebook)

1. **Settings cell** - seed, sample size, learning rate, epochs and other hyper parameters, all in one place
2. **Synthetic data** - a function generates features and target from a known rule plus noise. Comments define every feature and the target.
3. **Split** - `utils.train_val_test_split` makes training / validation / test sets (60/20/20). Features are standardised with `utils.standardise` using training statistics only (prevents data leakage).
4. **Model and cost** - a class holds the parameters, the prediction function, the cost and (for the NumPy models) the gradients.
5. **Training** - gradient descent updates the parameters and the training and validation loss are recorded every epoch.
6. **Loss curve and convergence** - `utils.plot_loss_curves` and `utils.check_convergence`.
7. **Evaluation** - metrics on validation and test data (MSE/R^2, or confusion matrix, accuracy, precision, recall, F1), plus plots.
8. **Interpretation** - a written discussion at the end of each notebook, the full write-up is in `summary.md`.

The NumPy notebooks also include a **gradient check** (analytic gradients compared with numerical ones).

## Reproducibility

Every notebook sets a seed in its Settings cell (`SEED`) and calls `utils.set_seed(SEED)`. The data generators and the splits use their own seeded random generators. Re-running a notebook on the same library versions gives the same numbers. Other PyTorch/NumPy versions or hardware can change the last digits (and for the CNN occasionally a percent), so the numbers quoted in `summary.md` may differ slightly on your machine. They were produced with Python 3, NumPy 2.5, pandas 3.0, matplotlib 3.11 and PyTorch 2.15 on CPU.

## Tutorials

`tutorials/` holds the completed tutorial notebooks. Run them from inside that folder (Tutorial 1 reads the two csv files next to it). Tutorials 7-10 use PyTorch, Tutorials 9 and 10 take a few minutes to train.
