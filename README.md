[![License](https://img.shields.io/badge/License-BSD%203--Clause-red.svg)](https://github.com/AaltoRSE/AaltoAD/blob/master/LICENSE)
![Python 3.12](https://img.shields.io/badge/python-3.12-blue.svg)


# AaltoAD

Based on [TranAD repository](https://github.com/imperial-qore/TranAD).
Original results were published in ["TranAD: Deep Transformer Networks for Anomaly Detection in Multivariate Time Series Data"](https://doi.org/10.48550/arXiv.2201.07284) accepted in VLDB 2022.

## Results
![Alt text](results/main.PNG?raw=true "results")

## Installation
This code needs Python 3.12 or higher. Dependencies are managed with [uv](https://docs.astral.sh/uv/):
```bash
uv sync
```
Run commands in the environment with `uv run`, e.g. `uv run python main.py ...` or `uv run pytest`.

## Dataset Preprocessing
Preprocess a dataset using the command
```bash
python3 preprocess.py <dataset>
```
where `<dataset>` is one of 'synthetic', 'SMD', 'SWaT', 'SMAP', 'MSL', 'WADI', 'MSDS', 'UCR', 'MBA', 'NAB', 'SWaT_physical', 'SWaT_netflow', 'SWaT_payload_netflow', a name starting with 'TOL', or 'nettraffic'. Run it once per dataset. See `python3 preprocess.py --help` for the CSV options of TOL and nettraffic.
Distribution rights to some datasets may not be available. Check the readme files in the `./data/` folder for more details.

## Result Reproduction
To run a model on a dataset, run the following command:
```bash
python3 main.py --model <model> --dataset <dataset> --retrain
```
where `<model>` can be any of 'TranAD', 'GDN', 'MAD_GAN', 'MTAD_GAT', 'MSCRED', 'USAD', 'OmniAnomaly', 'LSTM_AD', 'LSTM_AE', 'LSTM_Univariate', 'CAE_M', 'DAGMM', 'STAGNN', and dataset is the name of a preprocessed dataset. See `python3 main.py --help` for running experiment files, sweeps and reports. To train with 20% data, use the following command 
```bash
python3 main.py --model <model> --dataset <dataset> --retrain --less
```
Per-dataset and per-model constants are set in `AaltoAD/constants.py`.


> Note: to reproduce exact results of baselines, use their original codebases (links given in our paper) as the ones implemented in this repository are *not* the ones used in the paper, which used the original versions. The versions provided here are for use of initial comparison and may not be identical to the original versions.

For ablation studies, use the following models: 'TranAD_SelfConditioning', 'TranAD_Adversarial', 'TranAD_Transformer', 'TranAD_Basic'.

The output will provide anomaly detection and diagnosis scores and training time. For example:
```bash
$ python3 main.py --model TranAD --dataset SMAP --retrain 
Using backend: pytorch
Creating new model: TranAD
Training TranAD on SMAP
Epoch 0,        L1 = 0.09839354782306504
Epoch 1,        L1 = 0.039524692888342115
Epoch 2,        L1 = 0.022258711623482686
Epoch 3,        L1 = 0.01833707226553135
Epoch 4,        L1 = 0.016330517334598792
100%|███████████████████████████████████████████████████████████████████| 5/5 [00:03<00:00,  1.57it/s]
Training time:     3.1920 s
Testing TranAD on SMAP
{'FN': 0,
 'FP': 182,
 'Hit@100%': 1.0,
 'Hit@150%': 1.0,
 'NDCG@100%': 0.9999999999999999,
 'NDCG@150%': 0.9999999999999999,
 'TN': 7575,
 'TP': 748,
 'f1': 0.8915325929177795,
 'precision': 0.8043010666204187,
 'recall': 0.9999999866310163,
 'threshold': 0.16133320075167037}
```

All outputs can be run multiple times to ensure statistical significance. 

## Supplementary video

[![IMAGE ALT TEXT HERE](https://img.youtube.com/vi/b2fSzneXPsg/0.jpg)](https://www.youtube.com/watch?v=b2fSzneXPsg)

## Cite this work

Our paper is available in the Proceedings of VLDB: http://vldb.org/pvldb/vol15/p1201-tuli.pdf.

## License

BSD-3-Clause. 
Copyright (c) 2022, Shreshth Tuli.
All rights reserved.

Copyright (c) 2026, Jarno Rantaharju
All rights reserved.

See License file for more details.
