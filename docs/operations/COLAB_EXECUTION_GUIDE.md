# Colab Execution Guide

This guide explains exactly what to paste into Colab to run the current benchmark pipeline.

## 1. Setup Cell (paste first)

```python
!python --version
!pip install -q networkx numpy pandas matplotlib pyyaml
```

## 2. Bring Project Files Into Colab
Option A: upload a zip of the repository and unzip it.

```python
from google.colab import files
uploaded = files.upload()  # upload your project zip
```

Then unzip (replace filename):

```python
!unzip -q social_information_network.zip
%cd social_information_network
```

## 3. Run Benchmark (synthetic quick run)

```python
!python scripts/eval/run_benchmark.py --config configs/default.yaml --synthetic
```

Expected output includes:
- overall and test metrics (F1, Precision, Recall, FPR, AUC, detection lag)
- path to generated JSON results file

## 4. Generate Report Artifacts

```python
!python scripts/eval/generate_result_artifacts.py \
  --input results/default_roam_wiki/results.json \
  --out-dir results/reports/default_roam_wiki
```

Generated files:
- `results/reports/default_roam_wiki/metrics.csv`
- `results/reports/default_roam_wiki/summary.md`
- `results/reports/default_roam_wiki/metric_bars.png`

## 5. Visualize in Colab

```python
from PIL import Image
from IPython.display import display

display(Image.open('results/reports/default_roam_wiki/metric_bars.png'))
```

## 6. Download Results Back to Your Machine

```python
!zip -rq results_artifacts.zip results/reports/default_roam_wiki
from google.colab import files
files.download('results_artifacts.zip')
```

## 7. Add Results to Project
Place your downloaded report files under:
- `results/reports/<experiment_name>/`
- optional run metadata under `results/experiments/<experiment_name>/`

This keeps your project outputs organized similarly to the reference style but aligned with the new architecture.
