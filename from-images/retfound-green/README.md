# RETFound-Green age fine-tuning

This folder contains a RETFound-Green adaptation of the age-regression pipeline.
It keeps the same image sources, labels, QC handling, and fold split logic as the original `retfound` script.

## Setup

Create and activate the conda environment:

```bash
conda env create -f retfound-green-env.yml
conda activate retfound-green
```

Create checkpoint folder and download RETFound-Green weights:

```bash
mkdir -p /HDD2/data/olga/checkpoints/RETFound_Green
wget -P /HDD2/data/olga/checkpoints/RETFound_Green https://github.com/justinengelmann/RETFound_Green/releases/download/v0.1/retfoundgreen_statedict.pth
```

## Train

```bash
mkdir -p ./logs
nice nohup python -u finetune_age_continuous.py > ./logs/finetune_age_continuous.out 2> ./logs/finetune_age_continuous.err < /dev/null &
```
