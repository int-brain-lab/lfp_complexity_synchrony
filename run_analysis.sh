#!/usr/bin/env bash
# All statistics, figures and the manuscript PDF, from the features stored in this repository. No downloads.
set -euo pipefail
cd "$(dirname "$0")"
python p05_revised_analysis.py
python p00_select_and_freeze.py freeze
python p09_replication_analysis.py
python p10_replication_controls.py
python p06_revised_figures.py
python p11_replication_figure.py
python p07_manuscript.py
