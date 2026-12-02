# Rule-based screening of ship operational records

This repository holds a rule-based screening reference for one-minute operational records of ships: the rule file with every threshold, the code that applies it, a script that plots the flags on a record, and the catalogue of screening criteria. It accompanies

> Seo, Y., Kim, S.-Y., Kim, M., Kim, M.S., Kwak, Y.-M., Kim, J., Ahn, Y. Data screening and forward-in-time fuel-flow estimation without engine signals for twelve sister container ships (submitted).

## How the rules were built

The rules start from a classification society's screening guideline. Each criterion was applied to five years of one-minute records from twelve sister container ships, the flags of each rule were plotted on the record of every ship and inspected, and the rules were revised. The result is written in one rule file, so that the screening can be repeated on other records and each flag can be traced to a rule and a threshold. The rules were not verified against maintenance or fault records.

The rules belong to five types, and every flagged cell carries one bit per type:

| Bit | Rule type | Example |
|---|---|---|
| 1 | Static limit | fuel flow outside 0 to 12,000 L/h |
| 2 | Spike | a draught reading that leaves a centred 31-row median and returns |
| 4 | Rate of change | heading change above 20 degrees per minute |
| 8 | Freezing | a constant reading for 120 minutes while the ship is underway |
| 16 | Relation | daily median ratio of fuel flow to shaft power outside 0.13 to 0.26 L/kWh |

## Contents

| Path | Content |
|---|---|
| `rules/screening_rules_v1.4.yaml` | All rules of the reference (version 1.4): static limits, spikes, rates of change, freezing, and relations, with thresholds and state conditions |
| `rules/ship_scale_fix.yaml` | Per-ship scale correction applied before the rules |
| `code/rule_based_screening.py` | Reference implementation that applies the rule file to a one-minute record and writes a per-cell bit mask (one bit per rule type) and a berthing flag |
| `code/plot_flags.py` | Draws every variable of a record against time with the readings flagged by each rule type in a separate colour, and writes the flag counts per variable |
| `examples/make_synthetic_record.py` | Writes a synthetic record with injected faults of each rule type, to try the code without the proprietary records |
| `examples/synthetic_*.png`, `examples/synthetic_*.csv` | Output of the three commands below on the synthetic record |
| `docs/rules_table_en.md` | The rules as a table in English, with measurement-calibration values; actual lightweight and deadweight particulars are omitted |
| `docs/screening_guideline_ko.md`, `docs/criteria_catalogue_ko.csv` | Working guideline and catalogue of criteria with the number of flagged cells per criterion (in Korean) |

Ships are denoted A to L. Ships A to G belong to the first building series and ships H to L to the second.

## Trying the code on a synthetic record

```
python examples/make_synthetic_record.py                  # dataset/Ship A.csv and examples/synthetic_faults.csv
python code/rule_based_screening.py --vessels "Ship A"    # dataset_baseline/Ship A_flags.npz, results/outlier_baseline/
python code/plot_flags.py --ships "Ship A" --every 1      # figures/flags/Ship A/*.png and flag_counts.csv
```

The synthetic record is generated from formulas and random noise. It is not a measurement and does not describe a real ship. `examples/synthetic_faults.csv` lists the injected faults, and `examples/synthetic_flag_counts.csv` gives the resulting flag counts. The spike threshold is a per-ship quantile of the deviation from the local median, so the spike rule also flags the largest noise deviations of the synthetic record.

![Fuel flow of the synthetic record with the flags of each rule type](examples/synthetic_ME_FO_FLOW.png)

![Speed through water of the synthetic record with the flags of each rule type](examples/synthetic_SPEED_STW.png)

## Using other records

The code expects one CSV file per ship in `dataset/`, named `{ship}.csv`, with a `UTC` column (`YYYY-MM-DD HH:MM:SS`) and the 43 columns named in the rule file. It reads the rules from `rules/`, and writes the screened record and the flags to `dataset_baseline/` and summaries to `results/outlier_baseline/`. Run it from the repository root. Thresholds are changed in the rule file. Ship-specific entries of the rule file are keyed by ship name. The code uses PyTorch (CUDA if available), pandas, NumPy, and PyYAML, and the plotting script uses Matplotlib.

## Data

Actual vessel capacities, lightweight, deadweight maxima and design draught particulars are not distributed. Numeric screening thresholds are decision limits, not a table of vessel particulars. Calibrated mass limits are computed locally from the input records; those outputs must not be added to this public repository.

The measurement records are not part of this repository. They are proprietary to the ship operator and were provided through Korean Register; the records and the data derived from them can be shared only with the permission of the ship operator and Korean Register.

## License

MIT License (see `LICENSE`).
