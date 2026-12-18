# Scalable Fake Review Detection on YelpNYC: Fine-Tuned DistilBERT and RoBERTa vs. TF-IDF + Logistic Regression

Code, predictions, and analysis scripts accompanying the article *"Scalable Fake Review Detection Using Fine-Tuned DistilBERT and RoBERTa on Yelp Dataset"* (submitted to *Jurnal Sistem Komputer dan Informatika (JSON)*).

The study compares a TF-IDF + Logistic Regression baseline with fine-tuned DistilBERT (`distilbert-base-uncased`) and RoBERTa (`roberta-base`) on the YelpNYC benchmark (10.21% fake reviews), reporting threshold-independent metrics (PR-AUC, ROC-AUC), threshold selection on a validation split, bootstrap confidence intervals, an audit-queue and overlap analysis, and a computational benchmark (training time, VRAM, inference throughput) on a Tesla T4 GPU.

## 1. Data

| Item | Value |
| --- | --- |
| Source | Kaggle: [https://www.kaggle.com/datasets/ahtxham/yelp-nyc-labelled-dataset](https://www.kaggle.com/datasets/ahtxham/yelp-nyc-labelled-dataset) (uploaded by A. Shoukat; license listed as "Unknown", no description) |
| Original corpus | Rayana and Akoglu, *Collective opinion spam detection: Bridging review networks and metadata*, KDD 2015 |
| Files used | `yelp.csv` (reviews, 238.68 MB) and `Yelp NYC Metadata.csv` (labels, 8.96 MB); 359,052 rows each |
| Labels | Yelp filter output: recommended = genuine (0), filtered = fake (1) |
| After cleaning | 896 exact duplicate texts removed, 358,156 reviews (10.21% fake) |
| Split (stratified, seed 42) | train 250,709 / validation 53,723 / test 53,724 |

**The raw data are not included in this repository.** The Kaggle page lists the license as "Unknown" and gives no description, so the files are not redistributed here; download them from the link above (the corpus was originally released by Rayana and Akoglu). Place both files in your Google Drive project folder (`BASE_DIR` in the notebook, default `MyDrive/Riset_Yelp_JSON`).

## 2. Repository layout

```
notebooks/Project_6.ipynb               Colab notebook (data preparation, training, benchmarking, threshold selection, extra cells)
scripts/analysis_topk_overlap.py        confusion matrices, mean probabilities, top-5%/10% audit queues, overlap, PR-curve precision gaps
scripts/bootstrap_ci.py                 bootstrap 95% CIs and paired differences (validation-selected thresholds)
scripts/make_figures.py                 regenerates Figures 2-4 (300 dpi) from results/
scripts/make_summary_table.py           builds results/article_table3_summary.csv with the provenance of each number
results/*_predictions.npz               test-set labels, hard predictions, and fake-class probabilities
results/*_val_probs.npz                 validation-set labels and fake-class probabilities
results/*_metrics.json                  metrics written by the notebook at threshold 0.50 (see Provenance below)
results/tabel_threshold_validation_vs_oracle.csv   default vs. validation-selected vs. test-tuned (oracle) thresholds
results/benchmark_inferensi_terkontrol.csv         inference benchmark, median of 3 passes in one session
results/token_length_stats.csv                     token-length statistics of the test set (notebook cell SEL 13)
results/analysis_*.csv, bootstrap_*.csv            outputs of the scripts
figures/fig2..fig4_*.png                figures used in the article
```

## 3. Environment

* Google Colab, Tesla T4 GPU runtime (15.64 GB VRAM as reported by PyTorch); FP16 autocast for the Transformers.
* CPU used by TF-IDF + Logistic Regression: Intel Xeon, 2 vCPU (1 core, 2 threads), 13.6 GB RAM; the clock was 2.0-2.2 GHz depending on the Colab session.
* Python 3.13, scikit-learn 1.6.1, Hugging Face Transformers 5.24.1, PyTorch 2.14.1 (CUDA 13.0 build, `2.14.1+cu130`). All pinned versions are in `requirements.txt`.

## 4. How to reproduce

1. Open `notebooks/Project_6.ipynb` in Colab and mount Google Drive. Put the two data files in `BASE_DIR`.
2. Run cells **SEL 1, 2, 3** (setup, ingestion/cleaning/split, helper functions), then **SEL 4** (TF-IDF + LR), **SEL 5** (DistilBERT), **SEL 6** (RoBERTa; use **SEL 6b** if the session was interrupted and checkpoints are incomplete).
3. Run **SEL 8** for validation probabilities of TF-IDF + LR and DistilBERT (for RoBERTa use **SEL 8c**), then **SEL 9** (thresholds chosen on validation) and **SEL 10** (bootstrap CIs).
4. Run **SEL 12** (controlled inference benchmark) and **SEL 13** (token-length statistics). **SEL 11** (extra seeds) is optional and takes several GPU hours.
5. Copy the `*.npz`, `*.json`, and `*.csv` files from `OUTPUT_DIR` into `results/`, then run:

```bash
pip install -r requirements.txt
python scripts/analysis_topk_overlap.py
python scripts/bootstrap_ci.py          # ~2 min, reproduces notebook cell 10 (same seed)
python scripts/make_figures.py
python scripts/make_summary_table.py
```

Cell **SEL 7** of the notebook writes older tables and figures (`tabel_perbandingan_3_model.csv`, `fig1..3_*_300dpi.png`) that predate the final RoBERTa run; use `scripts/make_figures.py` instead.

## 5. Main results (test set, 53,724 reviews)

| Model | F1 fake @0.50 | F1 fake @validation cutoff | PR-AUC | ROC-AUC | Throughput (reviews/s) | Inference VRAM (MB) |
| --- | --- | --- | --- | --- | --- | --- |
| TF-IDF + LR | 29.49 | 29.75 (0.5812) | 0.2282 | 0.7245 | 4,809.9 (CPU) | 0 |
| DistilBERT | 28.85 | 31.98 (0.6328) | 0.2645 | 0.7390 | 1,099.3 | 528.6 |
| RoBERTa (retrained run) | 31.52 | 32.88 (0.6192) | 0.2717 | 0.7467 | 501.1 | 857.8 |

Bootstrap 95% CI of the paired RoBERTa - DistilBERT PR-AUC difference: +0.0075 (+0.0009 to +0.0144). See `results/bootstrap_paired_diff.csv`.

## 6. Provenance and caveats

* **RoBERTa:** the weights of the first RoBERTa run could not be recovered after an interrupted Colab session (the last checkpoint was incomplete). The model was retrained with the identical configuration and seed (42); all RoBERTa results here (`RoBERTa_*` files) are from the retrained run, whose selected checkpoint is step 6,000 (about 1.5 epochs). The first run reached F1 31.77%, PR-AUC 0.2773, ROC-AUC 0.7469 (from the notebook output; its prediction file was not archived).
* **Training time and training VRAM** in the article come from the initial session (TF-IDF + LR 2.56 min; DistilBERT 44.55 min and 1,974.0 MB; RoBERTa 86.81 min and 3,756.4 MB). The retrained RoBERTa took about 89 min across two sessions (estimated) and 3,738.4 MB.
* **`results/*_metrics.json`:** the timing/VRAM fields are not used in the article. In particular `DistilBERT_metrics.json` reports `Train_Time_Min = 0.4` and `Train_Peak_VRAM_MB = 769.5` because the cell was re-run from an already finished checkpoint; ignore those two fields. Classification metrics in these files are valid.
* **`benchmark_inferensi_terkontrol.csv`** was re-created by notebook cell SEL 12b from the values printed by SEL 12 (the CSV originally written by SEL 12 could not be located in Google Drive); the values are identical to the printed table.
* **Inference numbers** come from `benchmark_inferensi_terkontrol.csv` (models freshly loaded, median of 3 passes, one session). Earlier single-pass measurements right after training differed by up to ~45% and overstated inference VRAM (optimizer buffers still resident). Transformer timings exclude tokenization, which is reported separately.
* **Truncation:** inputs are truncated at 128 tokens, which affects 45.0% of test reviews (46.9% of genuine and 28.6% of fake reviews; DistilBERT tokenizer; see `results/token_length_stats.csv`). No ablation with longer windows was run.
* The split is a stratified random split and is not reviewer-disjoint; only exact duplicate texts were removed.
* Each model was trained with one seed (42). Bootstrap intervals reflect test-sampling uncertainty only.

## 7. License

Code: MIT (see `LICENSE`). The dataset is not redistributed; its Kaggle page lists no license ("Unknown").

## 8. Citation

```
Mattias Malanthon. "Scalable Fake Review Detection Using Fine-Tuned DistilBERT and RoBERTa on Yelp Dataset."
Jurnal Sistem Komputer dan Informatika (JSON), [year]. [DOI to be added after publication]
```
