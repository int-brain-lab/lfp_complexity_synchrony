# Cortical population synchrony tracks field-potential complexity in mice, even without silent periods

Code, extracted features and manuscript to reproduce:

> Schartner, M. *Cortical population synchrony tracks field-potential complexity in mice, even without silent periods*.

The latest compiled manuscript is [`report/laminar_bridge_report.pdf`](report/laminar_bridge_report.pdf).

Built on the IBL Brain-Wide Map dataset: https://www.nature.com/articles/s41586-025-09235-0
Data access: https://docs.internationalbrainlab.org/notebooks_external/data_structure.html

## Rebuilding the results, figures and manuscript

Everything after feature extraction runs from the files in this repository, in about a minute and without downloads:

```bash
conda env create -f environment.yml && conda activate lfp_complexity
./run_analysis.sh
```

Every number in the manuscript is filled into `manuscript_template.tex` from the result files by `p07_manuscript.py`.

## Extracting the features again (optional)

Download the compressed LFP (43 GB). Spikes are fetched through ONE when needed (about 50 GB for the replication); set up ONE first.

```bash
mkdir -p data && curl -o data/lf_compressed_v05_a2p5_fine_all_bwm.h5 \
  https://ibl-brain-wide-map-public.s3.amazonaws.com/resources/ibl-agent-data/lf_compressed_v05_a2p5_fine_all_bwm.h5
# or: export LFP_FILE=/path/to/lf_compressed_v05_a2p5_fine_all_bwm.h5
python p08_replication_extract.py --test   # recomputes one discovery session and compares it with the stored features
python p01_extract_laminar_bridge.py       # discovery features  -> results/bridge_*.npz
python p04_controls_extract.py 5           # discovery controls  -> results/ctrl_*.npz
python p08_replication_extract.py 6        # replication         -> replication/features/*.npz
```

Finished recordings are skipped, so delete the stored files first to recompute them.

## Contents

| File | Content |
|---|---|
| `common_lzc.py`, `lzc_algorithms.py` | paths and helpers; Lempel-Ziv complexity and spectral measures |
| `p01`, `p04` | feature extraction for the 16 discovery sessions |
| `p02_analyze_bridge.py` | earlier exploratory analysis; kept for its model-fitting helpers and `results/up_state_latencies.csv` |
| `p05_revised_analysis.py` | held-out-mouse models and all discovery statistics (Table 2) |
| `p06_revised_figures.py`, `p11_replication_figure.py` | Figs. 1-5; Fig. 6 |
| `p00_select_and_freeze.py` | the frozen model and the list of candidate recordings |
| `p08`, `p09`, `p10` | replication: extraction, planned tests, controls chosen afterwards |
| `replication/PROTOCOL.md` | replication plan, written before the new recordings were processed |
| `labels/argon`, `labels/neon` | sleep-wake labels (1 wake, 2 NREM, 3 REM), movement and pupil size per 4-s epoch for the probes used |

The labels come from an automatic scorer and have not been checked by a human scorer in these mice. The scorer was trained in part on
human-scored recordings from another laboratory. Those recordings and the scorer itself are not included.

AI agents wrote much of this code; see "Use of AI agents" in the manuscript.
