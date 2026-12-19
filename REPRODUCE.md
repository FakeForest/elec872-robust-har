# ELEC 872 | Robust and Confidence-Aware Human Activity Recognition under Sensor Corruption

Code and reference results for the six-page IEEE report, version 3. Run commands from the extracted folder. The reference run used Python 3.12, PyTorch 2.11.0 with CUDA 12.8, and an RTX 4090.

## Quick check without training

    python check_tables.py

This uses only the Python standard library. It recomputes the family-weighted macro-F1 scores in Tables II and III from 810 trial rows and the eight mixed-stream entries in Table IV from accepted and incorrect counts. It checks aggregation, not raw sensor inference. The reference folder remains separate from all newly generated outputs.

## Reproduce the experiments

Create a Python 3.12 environment and install dependencies.

    python -m venv .venv

Activate with .venv\Scripts\Activate.ps1 in Windows PowerShell or source .venv/bin/activate on Linux or macOS.

    python -m pip install -r requirements.txt

This installs the default PyTorch package. For the original NVIDIA build install the following before requirements.txt.

    python -m pip install torch==2.11.0 --index-url https://download.pytorch.org/whl/cu128

Download [UCI HAR, original ZIP](https://archive.ics.uci.edu/static/public/240/human%2Bactivity%2Brecognition%2Busing%2Bsmartphones.zip) from [UCI](https://doi.org/10.24432/C54S4K). Create a data directory and save the unextracted outer file as data/uci-har-official.zip. The checksum and subject split are recorded in protocol.json.

Run in order in a fresh extraction. The first script checks the input data. The main classification run trains all ten variants from scratch, including the four baselines. The follow-up reuses the saved A1 and A3 checkpoints. CPU execution can be slower. Exact values may vary by hardware.

    python check_pipeline.py
    python run_final.py
    python analyze_final.py
    python run_a4.py
    python verify_a4.py
    python plot_a4.py
    python plot_final.py

For an additional strict regression check, run python verify_final.py after analyze_final.py. It checks the original run's rounded scores and source hashes. A different hardware build may differ from these reference scores. Use fresh folders for repeated runs because the scripts write to the same output paths.

The preliminary validation experiments are optional for the main tables. To reproduce the validation smoothing trigger rates discussed in Section V-C, run the following in order after check_pipeline.py.

    python run_baselines.py
    python plot_baselines.py results/stage2
    python run_proposed.py

## Code and report map

- har_data.py and protocol.json define the inputs, subject split and paired faults.
- baseline_models.py contains the RF, CNN (A0), CNN-LSTM and MiniRocket pipelines.
- robust_har.py and selective_har.py implement augmentation, masking, preprocessing and calibration.
- Tables II and III use results/stage4/models.csv. Per-condition scores and paired intervals are in conditions.csv and paired_bootstrap.csv.
- Table IV uses the mixture rows in results/a4/summary.csv. A4 adjusts the acceptance decision on A1 and A3. It leaves class predictions unchanged. The analysis is exploratory because earlier test results motivated this rule. Weights use calibration participants only. See participant_check.csv for the leave-one-calibration-participant-out check.
- Figures 1 through 3 are report/stress.pdf, report/people.pdf and report/errors.pdf. Figure 4 is report_v3/risk.pdf from plot_a4.py. The separate report/risk.pdf is the original A3-only diagnostic.
- Table V combines local accuracy with the external publications cited in the paper. Different protocols prevent a direct ranking.

The archive omits raw data, model binaries, environment folders, caches and earlier reports. The reference CSVs contain scores as fractions. Multiply by 100 for percentages.
