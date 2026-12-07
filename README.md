# Label-Flipping Robustness of Federated IIoT Intrusion Detection and the Byte Cost of Post-Quantum Update Signatures

Code for the paper of the same title (Vidyashree H R, Vishal Jain, Golnoosh Manteghi).
It simulates federated intrusion detection on Edge-IIoTset with 10 gateways, label-flipping and
sign-flipping attackers, and four to six aggregation rules, and prints the byte overhead of
post-quantum signatures from the standards. Runs on a laptop CPU, no GPU needed.

## Files
| File | Purpose |
|---|---|
| `prepare_edge_iiotset.py` | Finds the ML CSV in the Kaggle zip, extracts it to `data\edge_iiot.csv`, prints columns and class counts |
| `fl_experiment.py` | Main experiment (preprocessing, Dirichlet split, attacks, aggregation rules, metrics, byte table) |
| `env_check_and_pq_bench.py` | Environment check and optional signature benchmark (liboqs) |
| `fl_experiment_v1_backup.py` | First-draft script that produced the results in the first submission draft |

## Requirements
Python 3.10+ (tested on 3.13.1), PyTorch (CPU, tested 2.7.0), scikit-learn (1.6.1), numpy, pandas, scipy.
```
pip install torch numpy pandas scikit-learn scipy
```
`liboqs-python` is optional and only needed for `--sign` timing (use WSL2 or Linux).

## Data
Download **Edge-IIoTset Cyber Security Dataset of IoT & IIoT** (Ferrag et al., IEEE Access 2022) from Kaggle.
The dataset is not redistributed here; follow its licence. Put the zip in the project folder, then:
```
python prepare_edge_iiotset.py
```
This writes `data\edge_iiot.csv` (label column `Attack_type`; `Attack_label` is dropped).

## Reproduce the paper
Common arguments: `--csv data\edge_iiot.csv --label Attack_type --drop Attack_label`

1. Centralized reference (about 15 s):
   `python fl_experiment.py <common> --only_centralized`
2. Main grid (alpha 1.0 and 0.1, 0/10/20/30% label-flipping, 5 seeds, 40 rounds):
   `python fl_experiment.py <common> --full --out main.csv`
3. Stronger attack and extra rules:
   `python fl_experiment.py <common> --alphas 1.0 0.1 --fracs 0.2 0.3 --attacks signflip --rules fedavg multikrum trimmed_mean median --seeds 1 2 3 4 5 --out signflip.csv`
4. Misspecified number of attackers f:
   `python fl_experiment.py <common> --alphas 1.0 --fracs 0.3 --f_offsets 0 -1 -2 --rules multikrum trimmed_mean --out misspec.csv`
5. Reproduce the first draft (duplicates kept, 3 seeds):
   `python fl_experiment.py <common> --full --no_dedup --seeds 1 2 3 --out draft.csv`
6. Optional signing time (needs liboqs): add `--sign`.

## Outputs
For `--out X.csv`: `X.csv` (one row per run: accuracy, macro-F1, false-positive rate on Normal, attack recall,
rejection statistics), `X_curves.csv` (macro-F1 every 5 rounds), `X_perclass.csv` (per-class precision, recall, F1).
The console prints mean and sample standard deviation over seeds, paired differences against FedAvg with
95% confidence intervals, and the analytic byte table.

## Implementation notes (also stated in the paper)
- Preprocessing: numeric columns plus port numbers stored as text; identifier-like columns (IPs, time, payload, URI, topics) dropped; quantile transform fitted on the pooled training split; 80/20 stratified split; at most 8000 rows per class.
- Model: MLP 35-128-64-15 (13,839 parameters, 55,356 B in float32). SGD lr 0.02, momentum 0.9 (reset each round), clip 5.
- For a given seed, all rules share the same partition, attacker set and initialization.
- Trimmed mean trims at least `--min_trim` values per side (default 1); Multi-Krum and trimmed mean are unweighted; FedAvg and FedProx are sample-weighted; `fedavg_uw` is an unweighted mean.
- `--dedup` (default on) removes duplicate feature+label rows before the split.
- Signature sizes come from FIPS 204 / Falcon spec / RFC 10024; they are not measured.

## Citation
Add after acceptance.

## Licence
Code: MIT (add a LICENSE file). Dataset: see the Kaggle / Edge-IIoTset licence.
