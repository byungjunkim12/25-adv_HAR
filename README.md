# Adversarial Attacks on WiFi CSI-based Human Activity Recognition

This repository contains the source code, pre-trained models, and evaluation scripts for the paper submitted to ACM MobiSys 2027.
The artifact enables reproduction of all experimental results presented in the paper, including adversarial attack evaluations across multiple WiFi sensing datasets and a real-time over-the-air demonstration.

## Repository Structure

```
.
├── GAIL/                    # GAIL (Generative Adversarial Imitation Learning) attack training
│   ├── trainGAIL.py         # Main GAIL training script
│   ├── export_model.ipynb   # Export trained policy weights for real-time deployment
│   ├── models/
│   │   ├── gail.py          # GAIL training loop
│   │   └── nets.py          # PolicyNetwork, ValueNetwork, Discriminator
│   └── utils/funcs.py
├── LSTM/                    # Target and surrogate model training
│   ├── trainLSTM.py         # BiLSTM model training (target/surrogate)
│   ├── trainLSTM_LOS.py     # LOS/NLOS-specific training
│   └── trainCNN.py          # CNN model training
├── compScheme/              # Comparison attack schemes
│   └── trainBC.py           # Behavioral Cloning attack training
├── genData/                 # Dataset preprocessing scripts
│   ├── genDataTAR.py        # TAR dataset (CSV → NumPy)
│   ├── genDataJAR.py        # JAR dataset (MATLAB .mat → NumPy)
│   ├── genDataJAR_LOS.py    # JAR LOS subset
│   ├── genDataJAR_NLOS.py   # JAR NLOS subset
│   └── genDataRUAR.py       # RUAR dataset (MATLAB .mat → NumPy)
├── utils/                   # Shared utilities
│   ├── utilities.py         # Attack implementations, evaluation, MIMO projection
│   ├── utilitiesDL.py       # Model architectures (VarLSTMNet, LSTMNet_BC, etc.)
│   └── utilities_CNN.py     # CNN-specific utilities
├── inputJson/               # Configuration files
│   ├── genData/             # Data preprocessing configs
│   ├── LSTM/                # LSTM training configs
│   ├── GAIL/                # GAIL training configs (per-activity)
│   └── BC/                  # Behavioral Cloning configs
├── model/selected/          # Pre-trained model checkpoints (52 files)
├── data/GAIL_weights/       # Exported GAIL policy weights (for real-time demo)
├── data_subset/             # Representative dataset subset for evaluation
│   ├── HAR_TAR/input_csv/   # TAR: 12 raw CSI recordings (.csv)
│   ├── HAR_JAR/mat/         # JAR: 300 CSI measurement files (.mat)
│   └── HAR_RUAR/mat/        # RUAR: 360 channel estimate files (.mat)
├── testbed/                 # Evaluation notebooks for paper figures
│   ├── tb_fig5b.ipynb       # Perturbation signal analysis
│   ├── tb_AAE_fig9a.ipynb   # Adversarial confusion matrices
│   ├── tb_fig10.ipynb       # PSR comparison across attacks
│   ├── tb_LOS_fig11.ipynb   # Cross-environment (LOS/NLOS) evaluation
│   ├── tb_fig12.ipynb       # Real-time demonstration results
│   ├── tb_ASR.ipynb         # ASR evaluation and ECDF analysis
│   └── tbData/              # Testbed measurement data
├── MATLAB/                  # MATLAB figure generation scripts (25 scripts)
├── real_time_demonstration/ # Real-time over-the-air attack system
│   ├── transmitter/         # C++ adversarial signal transmitter (USRP)
│   ├── gnuradio/            # GNU Radio flowgraph and OOT blocks
│   ├── MATLAB/              # Receiver-side processing
│   └── data/                # Demonstration data
└── README.md
```

## Requirements

### Python Environment

- Python 3.10+
- PyTorch >= 2.0 (with CUDA support recommended)
- NumPy
- SciPy
- scikit-learn
- matplotlib

Install dependencies:
```bash
pip install torch numpy scipy scikit-learn matplotlib pandas
```

### MATLAB (for figure generation)

- MATLAB R2023b or later (for `theme()` function support)

### Real-time Demonstration (optional)

- GNU Radio 3.10+
- USRP hardware (for over-the-air experiments)
- C++ compiler with C++17 support

## Dataset Setup

### Included Dataset Subset

A representative subset of the datasets is included in `data_subset/` for verification of the methodology and core claims:

| Dataset | Location | Files | Description |
|---------|----------|-------|-------------|
| TAR | `data_subset/HAR_TAR/` | 12 input + 12 annotation CSVs | Raw CSI recordings (2 per activity) |
| JAR | `data_subset/HAR_JAR/mat/` | 300 .mat files | CSI measurements in LOS environment |
| RUAR | `data_subset/HAR_RUAR/mat/` | 360 .mat files | MIMO channel estimates (72 per activity, 5 activities) |

All config files under `inputJson/` are pre-configured with `"dataPathBase": "./data_subset/"` to use this subset out of the box.

**Note:** Since this repository includes only a subset of the full datasets, results obtained from the subset may not be consistent with those reported in the paper. The subset is provided to verify the methodology and enable reviewers to run the code end-to-end.

### Full Dataset Setup

For the full datasets, update `dataPathBase` in all config files under `inputJson/` to match your local setup.

The expected directory layout under `dataPathBase`:

```
<dataPathBase>/
├── HAR_TAR/
│   ├── input_csv/              # Raw CSI files: input_<activity>*.csv, annotation_<activity>*.csv
│   └── dS_20_pad_5/            # Generated by genDataTAR.py
├── HAR_JAR/
│   ├── mat/E3/                 # Raw .mat files with CSI measurements
│   └── dS_8/                   # Generated by genDataJAR.py
└── HAR_RUAR/
    ├── mat/                    # Raw .mat files with MIMO channel estimates
    └── dS_2/                   # Generated by genDataRUAR.py
```

**Datasets used in the paper:**

| ID   | Description                         | Antennas   | Subcarriers | Sampling Rate | Activities |
|------|-------------------------------------|------------|-------------|---------------|------------|
| TAR  | Through-wall Activity Recognition   | 1 TX, 3 RX | 30          | 1000 Hz       | 6 (bed, fall, run, sitdown, standup, walk) |
| JAR  | Joint Activity Recognition          | 1 TX, 3 RX | 30          | 320 Hz        | 6 (still, fall, walk, turn, sitstand, pickup) |
| RUAR | Remote User Activity Recognition    | 2 TX, 2 RX | 26          | 100 Hz        | 5 (walk, run, sitstand, turn, still) |

### Data Preprocessing

After placing raw data, generate the processed NumPy files:

```bash
# From the repository root
python3 -m genData.genDataTAR -i TAR_dS_20
python3 -m genData.genDataJAR -i JAR_dS_8
python3 -m genData.genDataRUAR -i RUAR_dS_2
```

## Reproducing Results

### Overview of the Pipeline

The full experimental pipeline proceeds in four stages:

1. **Data Preprocessing** — Convert raw CSI data to NumPy arrays (`genData/`)
2. **Model Training** — Train target classifiers and surrogate models (`LSTM/`)
3. **Attack Training** — Train GAIL policies and Behavioral Cloning models (`GAIL/`, `compScheme/`)
4. **Evaluation** — Run attacks and generate figures (`testbed/`, `MATLAB/`)

Pre-trained models for all stages are provided in `model/selected/`, allowing direct reproduction of evaluation results (stages 3-4) without retraining.

### Using Pre-trained Models

All 52 pre-trained checkpoints are included in `model/selected/`. The naming convention is:

```
<dataset>_<role>_<arch>_<params>.cpkt

Examples:
  TAR_target_BiLSTM_dS_20.cpkt       — TAR target classifier
  TAR_surro_BiLSTM_dS_20.cpkt        — TAR surrogate model
  TAR_BC_BiLSTM_dS_20_iL_5.cpkt      — TAR Behavioral Cloning attack model
  TAR_GAIL_surro_BiLSTM_..._walk_pi.cpkt — TAR GAIL policy for "walk" activity
```

### Training from Scratch

All training scripts are run as Python modules from the repository root using the `-m` flag:
```bash
python3 -m <module_path> -i <config_name> -c <cuda_device>
```
where `-i` specifies the config file name (without `.json` extension) and `-c` the CUDA device index (-1 for CPU).

**Step 1: Train target and surrogate classifiers**
```bash
# Target models
python3 -m LSTM.trainLSTM -i LSTM_TAR_dS_20_target -c 0
python3 -m LSTM.trainLSTM -i LSTM_JAR_dS_8_target -c 0
python3 -m LSTM.trainLSTM -i LSTM_RUAR_dS_2_target -c 0

# Surrogate models
python3 -m LSTM.trainLSTM -i LSTM_TAR_dS_20 -c 0
python3 -m LSTM.trainLSTM -i LSTM_JAR_dS_8 -c 0
python3 -m LSTM.trainLSTM -i LSTM_RUAR_dS_2 -c 0
```

**Step 2: Train attack models**
```bash
# Behavioral Cloning
python3 -m compScheme.trainBC -i BC_TAR_dS_20 -c 0
python3 -m compScheme.trainBC -i BC_JAR_dS_8 -c 0
python3 -m compScheme.trainBC -i BC_RUAR_dS_2 -c 0

# GAIL (one policy per activity)
python3 -m GAIL.trainGAIL -i TAR_nH_200_LR_5e-6_iL_5_bed -c 0
python3 -m GAIL.trainGAIL -i TAR_nH_200_LR_5e-6_iL_5_fall -c 0
# ... repeat for each activity (configs in inputJson/GAIL/)
```

**Step 3: Evaluate and generate figures**

See the Figure Reproduction section below.

## Figure Reproduction

### Python Evaluation Notebooks (`testbed/`)

Run with Jupyter:
```bash
cd testbed
jupyter notebook
```

| Notebook              | Paper Figure | Description |
|-----------------------|-------------|-------------|
| `tb_ASR.ipynb`        | Fig. 6     | ASR vs. PSR (disable `getRealAdv` in `getAcc` for digital-only evaluation) |
| `tb_ASR.ipynb`        | Fig. 7(a-b) | ASR vs. PSR per dataset (`remoteAtt = True` for remote, `False` for digital) |
| `tb_ASR.ipynb`        | Fig. 8     | Partial activity knowledge (4-activity surrogate/target, configs `*_4act_graw`) |
| `tb_ASR.ipynb`        | Fig. 9(a-b) | Alternative model evaluations (use configs such as `LSTM_TAR_dS_2_survey`, `LSTM_RUAR_dS_2_ImgFi`) |
| `tb_AAE_fig9a.ipynb`  | Fig. 9(a)  | Adversarial evaluation when target model is Model D |
| `tb_fig5b.ipynb`      | Fig. 5(b)  | Perturbation signal analysis (time and frequency domain) |
| `tb_fig10.ipynb`      | Fig. 10    | PSR distribution over time |
| `tb_LOS_fig11.ipynb`  | Fig. 11    | Cross-environment (LOS/NLOS) attack evaluation |
| `tb_fig12.ipynb`      | Fig. 12    | Real-time demonstration results |

**Note:** Notebooks load pre-trained models from `model/selected/` and config files from `inputJson/LSTM/`. Verify that paths in the notebook cells match your local setup.

### MATLAB Figure Scripts (`MATLAB/`)

Each script generates one or more subplots for the paper figures. When several scripts are listed for one figure, they draw the panels of a single figure: run them in the listed order in the same MATLAB session, and the last one exports the PDF. Figures are saved to `./figure/` (set by `figure_save_path` at the top of each script).

| Script(s) (run in this order)      | Paper Figure | Output (`figure/`) | Description |
|------------------------------------|-------------|--------------------|-------------|
| `figure_dSamp_line.m`              | Fig. 5(a)   | `fig5a_surro_dSamp.pdf` | HAR accuracy vs. sampling frequency |
| `figure_ASR_remote_Oracle.m`       | Fig. 6      | `fig6_ASR_Oracle.pdf` | ASR vs. PSR with Oracle comparison |
| `figure_ASR_remote_TAR.m`, `..._JAR.m`, `..._RUAR.m`  | Fig. 7(a) | `fig7a_ASR_remote.pdf` | Remote attack ASR |
| `figure_ASR_digital_TAR.m`, `..._JAR.m`, `..._RUAR.m` | Fig. 7(b) | `fig7b_ASR_digital.pdf` | Digital domain ASR evaluation |
| `figure_ASR_4act_target_TAR.m`, `figure_ASR_4act_surro_TAR.m` | Fig. 8 | `fig8_ASR_4act.pdf` | Partial activity knowledge (surrogate 6 / target 4, surrogate 4 / target 6) |
| `figure_RUAR_2.m`, `figure_RUAR_1.m`, `figure_JAR_2.m`, `figure_JAR_1.m`, `figure_TAR_2.m`, `figure_TAR_1.m` | Fig. 9(a) | `fig9a_ASR_models.pdf` | ASR vs. PSR for unmatched target models (Models A–F) |
| `figure_TAR1_act.m`, `figure_RUAR1_act.m` | Fig. 9(b) | `fig9b_acc_act.pdf` | Per-activity accuracy under attack |
| `figure_targetAcc_NLOS.m`, `figure_targetAcc_LOS.m` | Fig. 11 | `fig11_targetAcc_LOS_NLOS.pdf` | Cross-environment target accuracy (LOS/NLOS) |
| `figure_RUAR_real.m`               | Fig. 12     | `fig12_ASR_BER_demo.pdf` | Real-time demo (RUAR, 2×2 MIMO): ASR (real-time vs. offline) and link quality (BER, packet success) |
| `figure_RUAR_asr.m`, `figure_RUAR_link.m` | Fig. 12 | `fig12_ASR_demo.pdf`, `fig12_link_quality.pdf` | Same demo as separate panels: ASR, and BER/packet success for spatial multiplexing and diversity (data in `RUAR_real_data.m`) |
| `real_time_demonstration/MATLAB/figure_cdf_BER.m` | Fig. 12 | `fig12_cdf_BER.pdf` | BER CDF from real-time demonstration (requires real-time demo data) |
| `figure_ASR_defense_TAR.m`         | Fig. 13     | `fig13_ASR_defense.pdf` | ASR under defense mechanisms |

## Real-time Demonstration

The `real_time_demonstration/` directory contains the complete system for over-the-air adversarial attacks using USRP software-defined radios.

- **Transmitter** (`transmitter/`): C++ implementation that reads exported GAIL policy weights and generates adversarial OFDM signals in real time.
- **GNU Radio** (`gnuradio/`): OFDM MIMO channel estimation flowgraph and out-of-tree (OOT) blocks for synchronization and channel estimation.
- **Receiver** (`MATLAB/`): MATLAB scripts for receiver-side signal processing, including MIMO detection (ZF, ML) and BER computation.

The exported policy weights used by the transmitter are in `data/GAIL_weights/` (text format) and `model/selected/policy_weights.csv`.

## Configuration Files

Training configurations are stored as JSON files in `inputJson/`. Key parameters:

**LSTM configs** (`inputJson/LSTM/`):

| Parameter      | Description |
|---------------|-------------|
| `dataPathBase` | Root path to datasets (update to your local path) |
| `dataType`     | Dataset identifier: TAR, JAR, or RUAR |
| `dSamp`        | Downsampling factor |
| `padLen`       | Padding length (number of pre-activity samples) |
| `nHidden`      | LSTM hidden dimension (default: 200) |
| `biDir`        | Bidirectional LSTM (true/false) |
| `surro`        | Train as surrogate (true) or target (false) |
| `targetType`   | Model architecture: BiLSTM, att, survey, STC, STCnew, ImgFi, AAE |
| `learningRate`  | Optimizer learning rate |

**GAIL configs** (`inputJson/GAIL/`, one per activity):

| Parameter         | Description |
|-------------------|-------------|
| `targetModelName` | Target classifier checkpoint name |
| `surroModelName`  | Surrogate model checkpoint name |
| `nHiddenGAIL`     | GAIL policy hidden dimension (default: 200) |
| `inputLen`        | Observation window length (default: 5) |
| `trainActs`       | Activity to train the policy for (e.g., `["bed"]`) |
| `trainConfig`     | GAIL hyperparameters (num_iters, lambda, gae_gamma, etc.) |

## License

This artifact is provided for review purposes only.
