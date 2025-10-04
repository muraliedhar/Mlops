# ML Ops Assignment 1 — Boston Housing (Scikit-learn)

This repo implements the required ML workflow: Decision Tree (branch `dtree`) and Kernel Ridge (branch `kernelridge`) on the Boston Housing dataset reconstructed per the assignment instructions.

## Quickstart

```bash
# 1) Create and activate a conda env (example)
conda create -n boston-ml python=3.11 -y
conda activate boston-ml

# 2) Install dependencies
pip install -r requirements.txt

# 3) Run Decision Tree
python train.py

# 4) Run Kernel Ridge
python train2.py
```

Expected log lines will include the **Test MSE** for each model.

## Dataset
Per instructions (sklearn has deprecated the dataset), we reconstruct from the CMU URL.

## Repo layout
```
.
├── README.md
├── requirements.txt
├── misc.py
├── train.py            # DecisionTreeRegressor
├── train2.py           # KernelRidge
├── artifacts/          # models are saved here by default
└── .github/workflows/ci.yml   # GitHub Actions workflow (triggers on pushes to kernelridge)
```

## Branching workflow (commands to run in your local repo)

```bash
# init repo
git init
git add .
git commit -m "Initial commit: base files"

# create dtree branch and add dtree work
git checkout -b dtree
git commit --allow-empty -m "dtree branch created"
git push -u origin dtree

# merge dtree into main
git checkout -b main
git merge dtree --no-ff -m "Merge dtree into main"
git push -u origin main

# create kernelridge branch from main, add kernel ridge + CI
git checkout -b kernelridge
git add .github/workflows/ci.yml train2.py
git commit -m "kernelridge: add KernelRidge model and CI workflow"
git push -u origin kernelridge
```

## CI (GitHub Actions)

- The workflow in `.github/workflows/ci.yml` runs on **pushes to `kernelridge`**.
- It checks out code, installs deps, and runs `python train.py` and `python train2.py`.
- The Action logs will display both models' **Test MSE**.
