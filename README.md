# Knowledge distillation for tuberculosis detection on chest radiographs

Code and result files for a study of knowledge distillation (KD) for tuberculosis (TB) classification on 800 public chest radiographs. The study asks whether the small AUC gains usually reported for KD can be told apart from sampling and training variation.

The radiographs and trained weights are not included. The result files are, so the statistics can be reproduced without any training.

## Reproduce the statistics

```
pip install -r requirements.txt
python uncertainty_analysis.py
```

This prints the detectable differences, the eight-seed confidence intervals, the 16-setting grid with the original and the repeated baselines, the shared-baseline probabilities and the CKA correlation.

## Data

Download the images and place them in `data/`:

| Folder | Source |
|---|---|
| `data/ChinaSet_AllFiles/` | [Shenzhen set](https://data.lhncbc.nlm.nih.gov/public/Tuberculosis-Chest-X-ray-Datasets/Shenzhen-Hospital-CXR-Set/index.html), National Library of Medicine |
| `data/MontgomerySet/` | [Montgomery County set](https://data.lhncbc.nlm.nih.gov/public/Tuberculosis-Chest-X-ray-Datasets/Montgomery-County-CXR-Set/MontgomerySet/index.html), National Library of Medicine |
| `data/TBX11K/` | [TBX11K](https://mmcheng.net/tb/) |

The first two folders need a `CXR_png/` subfolder. `data/TBX11K/` needs `imgs/` and `lists/`.

## Run the experiments

Run everything from this folder, in this order.

| Step | File | Output |
|---|---|---|
| Experiment 1, ViT-B/16 to DeiT-Tiny | `kd_tb_phase1.ipynb` | `results_per_seed.csv`, `results_summary.csv` |
| Experiment 1, DeiT-Tiny to MobileNetV3-Small | `kd_tb_phase2.ipynb` | `results_phase2_*.csv` |
| Experiment 2, four students and eight seeds | `kd_tb_phase3.ipynb` | `results_phase3_per_seed.csv`, `results_phase3_summary.csv`, `results_phase3_significance.csv`, `results_phase3_efficiency.csv` |
| Experiment 2, 192-run grid | `kd_tb_phase3_ablation.py`, `kd_tb_phase3_ablation_report.py` | `results_phase3_ablation.csv` |
| Experiment 2, repeated baselines | `kd_tb_phase3_ablation.py` (seeds 0 and 7), `retrain_baseline_s42.py --all` (seed 42) | `results_phase3_why_auc_check_allseeds.csv`, `results_baseline_retrain_s42.csv` |
| Experiment 2, CKA and agreement | `kd_tb_phase3_why_allseeds.py` | `results_phase3_why_*.csv` |
| Experiment 3, explanation-based distillation | `ked_tb_experiment.py --development`, then `--sweep`, then `ked_tb_sweep_report.py` | `results_ked_*.csv` |
| TBX11K, full images | `tbx11k_ceiling_check.py` | `results_tbx11k_ceiling.csv` |
| TBX11K, shortcut classifiers | `tbx11k_shortcut_audit.py` | `results_tbx11k_shortcut_audit.csv` |
| Lung-cropping control | `make_lung_crops.py`, `lungcrop_experiment.py`, `lungcrop_audit.py` | `results_lungcrop*.csv` |
| Uncertainty analysis | `uncertainty_analysis.py` | printed |

`python -m unittest test_ked_tb` runs the 19 tests of the explanation-based distillation code.

## Notes

- Training was run on an Apple M1 Pro with PyTorch 2.8.0 (MPS). Repeated runs with the same seed can give different AUCs, which is part of what the study measures.
- The seed sets the train, validation and test split as well as the training randomness.
- The full grid takes about 4.5 days on this computer.
