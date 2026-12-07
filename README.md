# MAST-PD-subtyping

Analysis code for *A Protocol-Controlled Evaluation of Walking-State EEG Markers for
Parkinson's Disease Motor Subtyping: An Audit of Microstate-Anchored Spectral Topography*.
It reproduces the leave-one-subject-out (LOSO) results, the protocol ladder, the 200 label
permutations and the 20 window-count equalisation draws. No data are included.

## Data

Download the public datasets and place them as follows:

| Dataset | Location |
|---|---|
| [ds007526](https://openneuro.org/datasets/ds007526/versions/1.0.2) v1.0.2 (local folder name `ds00007526`) | `data/raw/ds00007526/` |
| [MultimodalFoG](https://data.mendeley.com/datasets/t8j8v4hnm4) (EMG control only) | `data/raw/MultimodalFoG/` |

Cleaned caches, features and results are written to `data/clean/` and `results_nomuscle/`.
Install the dependencies with `pip install -r requirements.txt`.

## Folds and seeds

LOSO has no random split: fold *i* holds out participant *i* of the participant table, so the
tables in `folds/` fix every partition used in the paper.

| File | Participants |
|---|---|
| `folds/loso_pigd_vs_td_n87.tsv` | 44 PIGD, 43 TD |
| `folds/loso_pd_vs_hc_n127.tsv` | 104 PD, 23 HC |
| `folds/loso_three_class_n110.tsv` | 23 HC, 44 PIGD, 43 TD |
| `folds/excluded_from_subtype_analysis.tsv` | 17 PD excluded from subtyping, with reason |

All random seeds are listed in `seeds.tsv` (base seed 42; permutations and draws are generated
sequentially from `numpy.random.default_rng`).

## Scripts (`code/`)

Run in this order.

| Step | Script | Output |
|---|---|---|
| Preprocessing and quality control | `preprocess.py` | cleaned participant caches, QC report |
| Participant-level spectral features | `features.py` | `features_rest.tsv`, `features_walk.tsv` |
| Subtype labels (Stebbins criteria) | `subtype_labels.py` | `subtype_labels.tsv` |
| Microstate maps per window | `microstate_maps.py` | window cache for back-fitting |
| Main LOSO results (Table 2, Figs. 2, 5) | `loso_main.py` | `results_nomuscle/loso_main/` |
| Protocol ladder, permutations, equalisation, C-grid (Tables 3–4, Fig. 4) | `robustness.py` | `results_nomuscle/robustness/` |
| Split-half reliability under LOSO (Fig. S2) | `reliability.py` | `results_nomuscle/subtype/pigd_td_reliability_walk/` |
| Artefact controls | `artefact_controls.py` | control tables |
| Cross-dataset EMG control (Fig. 3) | `preprocess_fog.py`, `emg_control.py` | cleaned MultimodalFoG windows, EMG control tables |
| Figures | `fig_loso_subtype.py`, `fig_emg_control_rev1.py`, `fig_reliability.py`, `fig_supp_s9_rev1.py` | manuscript figures |

`microstate_lib.py` and `loso_lib.py` are imported as libraries (templates, back-fitting, DeLong
and bootstrap helpers). `config.py` resolves every path relative to the repository.

Microstate templates are learned inside each training fold. For bit-level reproducibility run
`loso_main.py` with intra-op threading pinned to one thread (`R3_PIN_THREADS=1`, the default).

## Licence

MIT (see `LICENSE`).
