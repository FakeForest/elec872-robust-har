# Robust and Confidence-Aware Human Activity Recognition under Sensor Corruption

**ELEC 872 · AI and Interactive Systems · Queen's University · Fall 2026**

[Read the six-page IEEE report](submission/ELEC872_IEEE_Report_v3.pdf) · [Download the code and reference results](submission/ELEC872_Code_v3.zip?raw=true) · [Reproduction instructions](REPRODUCE.md)

How well can a phone recognize activity when readings are noisy, samples go missing, or a sensor stops working? This project evaluates four baselines and six CNN variants on 2,947 windows from the nine official UCI HAR test participants. It also tests when an application should withhold an uncertain activity update.

## Key results

| CNN | Clean macro-F1 | Mean macro-F1 under corruption |
| --- | ---: | ---: |
| A0 · Clean training | 92.28% | 80.50% |
| A1 · Corruption augmentation | 93.39% | 89.80% |
| A2 · Augmentation and missing-value mask | 93.19% | 89.65% |
| A3 · Mask, interpolation and adaptive smoothing | 92.67% | 89.29% |

The corruption score weights Gaussian noise, timestamp loss and channel loss equally. Scores average three training runs. [All models and ablations](reference/stage4/models.csv)

On mixed test windows, accepting the most confident 90% of A1 predictions reduced the error rate from **9.23% to 4.92%**. The exploratory A4 rule adjusts acceptance scores by sensor and predicted activity. It changed accepted error from 4.92% to 4.94% on A1 and from 5.97% to 5.85% on A3. Both paired intervals included zero. [Selective results](reference/a4/summary.csv) · [Paired comparisons](reference/a4/paired_bootstrap.csv)

## Verify the reported tables

Download the code archive and run the following from the extracted directory, or run it at the root of this repository.

```bash
python check_tables.py
```

This uses the Python standard library and the bundled trial counts. It checks the aggregation in Tables II–IV without retraining. To reproduce training and figures, follow [REPRODUCE.md](REPRODUCE.md). The original [UCI HAR dataset](https://doi.org/10.24432/C54S4K) and model binaries are excluded.

## Where to start

| Task | Files |
| --- | --- |
| Data splits and simulated failures | [protocol.json](protocol.json), [har_data.py](har_data.py) |
| Baselines and robust CNN variants | [baseline_models.py](baseline_models.py), [robust_har.py](robust_har.py) |
| Train and evaluate | [run_final.py](run_final.py), [analyze_final.py](analyze_final.py) |
| Confidence and exploratory A4 comparison | [selective_har.py](selective_har.py), [run_a4.py](run_a4.py) |
| Recreate the report figures | [plot_final.py](plot_final.py), [plot_a4.py](plot_a4.py) |
