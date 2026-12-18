"""Regenerates Figures 2-4 of the article from results/ (300 dpi). Throughput comes from
results/benchmark_inferensi_terkontrol.csv (median of 3 passes, single session)."""
import argparse, os
import numpy as np, pandas as pd, matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt, seaborn as sns
from sklearn.metrics import (confusion_matrix, roc_curve, precision_recall_curve, roc_auc_score,
                             average_precision_score, f1_score)
ap = argparse.ArgumentParser()
ap.add_argument('--results', default='results'); ap.add_argument('--out', default='figures')
a = ap.parse_args(); os.makedirs(a.out, exist_ok=True)
names = {'TFIDF_LR': 'TF-IDF + LR', 'DistilBERT': 'DistilBERT', 'RoBERTa': 'RoBERTa'}
P = {names[k]: np.load(os.path.join(a.results, f'{k}_predictions.npz')) for k in names}
plt.rcParams.update({'font.family': 'DejaVu Serif', 'font.size': 10, 'axes.titlesize': 11, 'axes.labelsize': 10})

fig, axes = plt.subplots(1, 3, figsize=(13.4, 3.9), dpi=300)
for ax, (n, p) in zip(axes, P.items()):
    cm = confusion_matrix(p['y_true'], (p['y_prob'] >= .5).astype(int))
    sns.heatmap(cm, annot=True, fmt=',d', cmap='Blues', cbar=False, ax=ax,
                xticklabels=['Genuine (0)', 'Fake (1)'], yticklabels=['Genuine (0)', 'Fake (1)'])
    ax.set_title('TF-IDF + LR (Baseline)' if n == 'TF-IDF + LR' else n, fontweight='bold')
    ax.set_xlabel('Predicted Label'); ax.set_ylabel('True Label')
plt.tight_layout(); plt.savefig(os.path.join(a.out, 'fig2_confusion_matrices.png'), dpi=300); plt.close()

col = {'TF-IDF + LR': '#2ca02c', 'DistilBERT': '#1f77b4', 'RoBERTa': '#d62728'}
fig, (a1, a2) = plt.subplots(1, 2, figsize=(11.1, 4.3), dpi=300)
for n, p in P.items():
    y, s = p['y_true'], p['y_prob']; f, t, _ = roc_curve(y, s); pr, rc, _ = precision_recall_curve(y, s)
    a1.plot(f, t, color=col[n], lw=2, label=f'{n} (ROC-AUC = {roc_auc_score(y, s):.4f})')
    a2.plot(rc, pr, color=col[n], lw=2, label=f'{n} (PR-AUC = {average_precision_score(y, s):.4f})')
a1.plot([0, 1], [0, 1], 'k--', lw=1, alpha=.6); a1.set_title('Receiver Operating Characteristic (ROC)', fontweight='bold')
a1.set_xlabel('False Positive Rate'); a1.set_ylabel('True Positive Rate (Recall)'); a1.legend(loc='lower right'); a1.grid(alpha=.3)
a2.set_title('Precision-Recall Curve (Imbalanced Evaluation)', fontweight='bold'); a2.set_xlabel('Recall'); a2.set_ylabel('Precision')
a2.legend(loc='upper right'); a2.grid(alpha=.3)
plt.tight_layout(); plt.savefig(os.path.join(a.out, 'fig3_roc_pr_curves.png'), dpi=300); plt.close()

bench = pd.read_csv(os.path.join(a.results, 'benchmark_inferensi_terkontrol.csv')).set_index('Model')['Throughput_median']
f1 = [f1_score(p['y_true'], (p['y_prob'] >= .5).astype(int)) * 100 for p in P.values()]
mf = [f1_score(p['y_true'], (p['y_prob'] >= .5).astype(int), average='macro') * 100 for p in P.values()]
tp = [bench[k] for k in names]
fig, (b1, b2) = plt.subplots(1, 2, figsize=(11.1, 4.2), dpi=300)
x = np.arange(3); w = .36
r1 = b1.bar(x - w/2, f1, w, label='F1-Score (Fake Class)', color='#2b5c8f'); r2 = b1.bar(x + w/2, mf, w, label='Macro F1-Score', color='#6baed6')
b1.set_ylabel('Score (%)'); b1.set_title('Classification Quality Comparison (Threshold = 0.50)', fontweight='bold')
b1.set_xticks(x); b1.set_xticklabels(list(P)); b1.set_ylim(0, 100); b1.legend(); b1.grid(axis='y', alpha=.3)
b1.bar_label(r1, padding=3, fmt='%.2f', fontsize=8.5); b1.bar_label(r2, padding=3, fmt='%.2f', fontsize=8.5)
bt = b2.bar(list(P), tp, width=.45, color=['#2ca02c', '#1f77b4', '#ff7f0e']); b2.set_ylabel('Throughput (Reviews / Second)')
b2.set_title('Inference Speed on Test Set (53,724 Reviews)', fontweight='bold'); b2.set_ylim(0, max(tp) * 1.18)
b2.grid(axis='y', alpha=.3); b2.bar_label(bt, padding=3, fmt='%.1f', fontsize=9)
plt.tight_layout(); plt.savefig(os.path.join(a.out, 'fig4_quality_vs_throughput.png'), dpi=300); plt.close()
print('saved to', a.out)
