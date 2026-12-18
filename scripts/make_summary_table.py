"""Builds results/article_table3_summary.csv with the provenance of every number used in Table 3.
Training time / training VRAM come from the initial Colab session (see README, 'Provenance')."""
import argparse, json, os
import pandas as pd
ap = argparse.ArgumentParser(); ap.add_argument('--results', default='results'); a = ap.parse_args()
M = ['TFIDF_LR', 'DistilBERT', 'RoBERTa']
met = {m: json.load(open(os.path.join(a.results, f'{m}_metrics.json'))) for m in M}
bench = pd.read_csv(os.path.join(a.results, 'benchmark_inferensi_terkontrol.csv')).set_index('Model')
train = {'TFIDF_LR': (2.56, 0.0), 'DistilBERT': (44.55, 1974.0), 'RoBERTa': (86.81, 3756.4)}  # initial session
N = 53724
rows = [('Trainable parameters (M)', 'metrics.json', {m: met[m]['Params_M'] for m in M}),
        ('Training time (min)', 'initial session', {m: train[m][0] for m in M}),
        ('Training peak VRAM (MB)', 'initial session', {m: train[m][1] for m in M})]
for k, lab in [('Accuracy', 'Accuracy (%)'), ('Precision', 'Precision (Fake, %)'), ('Recall', 'Recall (Fake, %)'), ('F1_Score', 'F1-Score (Fake, %)'),
               ('Macro_F1', 'Macro F1-Score (%)'), ('ROC_AUC', 'ROC-AUC'), ('PR_AUC', 'PR-AUC'), ('MCC', 'MCC')]:
    rows.append((lab, 'metrics.json (RoBERTa = retrained run)', {m: met[m][k] for m in M}))
rows += [('Test inference time (s)', 'benchmark (median of 3)', {m: bench.loc[m, 'Inf_sec_median'] for m in M}),
         ('Latency per 1,000 reviews (s)', 'derived from median throughput', {m: round(1000 / bench.loc[m, 'Throughput_median'], 3) for m in M}),
         ('Throughput (reviews/s)', 'benchmark (median of 3)', {m: bench.loc[m, 'Throughput_median'] for m in M}),
         ('Throughput incl. tokenization (reviews/s)', 'benchmark', {m: bench.loc[m, 'Throughput_incl_tokenization'] for m in M}),
         ('Inference peak VRAM (MB)', 'benchmark (fresh model)', {m: bench.loc[m, 'Inf_Peak_VRAM_MB'] for m in M})]
df = pd.DataFrame([{'Metric': r, 'Source': s, **{m: v[m] for m in M}} for r, s, v in rows])
df.to_csv(os.path.join(a.results, 'article_table3_summary.csv'), index=False); print(df.to_string(index=False))
