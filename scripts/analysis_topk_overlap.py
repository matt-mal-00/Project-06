"""Confusion matrices, mean probabilities, top-k audit queues, overlap of detected fake reviews,
and precision gaps on the PR curve. Reads results/*_predictions.npz (test set, threshold 0.50)."""
import argparse, os
import numpy as np, pandas as pd
from sklearn.metrics import confusion_matrix, precision_recall_curve

ap = argparse.ArgumentParser()
ap.add_argument('--results', default='results')
a = ap.parse_args()
names = {'TFIDF_LR': 'TF-IDF + LR', 'DistilBERT': 'DistilBERT', 'RoBERTa': 'RoBERTa'}
P = {k: np.load(os.path.join(a.results, f'{k}_predictions.npz')) for k in names}
y = P['TFIDF_LR']['y_true']
assert all((p['y_true'] == y).all() for p in P.values()), 'label order differs between models'
n, pos = len(y), int(y.sum())

rows = []
for k, p in P.items():
    tn, fp, fn, tp = confusion_matrix(y, (p['y_prob'] >= .5).astype(int)).ravel()
    rows.append(dict(Model=names[k], TN=tn, FP=fp, FN=fn, TP=tp, FPR_pct=round(fp / (tn + fp) * 100, 2),
                     Mean_prob_genuine=round(p['y_prob'][y == 0].mean(), 4), Mean_prob_fake=round(p['y_prob'][y == 1].mean(), 4)))
pd.DataFrame(rows).to_csv(os.path.join(a.results, 'analysis_confusion_meanprob.csv'), index=False)

rows = []
for frac in (0.05, 0.10):
    kk = int(round(frac * n))
    for k, p in P.items():
        idx = np.argsort(-p['y_prob'], kind='stable')[:kk]
        tp = int(y[idx].sum())
        rows.append(dict(Queue=f'top {int(frac*100)}%', K=kk, Model=names[k], Fake_found=tp,
                         Precision_pct=round(tp / kk * 100, 2), Recall_pct=round(tp / pos * 100, 2)))
pd.DataFrame(rows).to_csv(os.path.join(a.results, 'analysis_topk.csv'), index=False)

S = {k: (p['y_prob'] >= .5) & (y == 1) for k, p in P.items()}
L, D, R = S['TFIDF_LR'], S['DistilBERT'], S['RoBERTa']
cnt = lambda m: int(m.sum())
ov = {'fake reviews in test set': pos, 'caught by all three': cnt(L & D & R),
      'missed by all three': cnt(~L & ~D & ~R & (y == 1)),
      'DistilBERT catches, TF-IDF+LR misses': cnt(D & ~L), 'TF-IDF+LR catches, DistilBERT misses': cnt(L & ~D),
      'RoBERTa catches, TF-IDF+LR misses': cnt(R & ~L), 'TF-IDF+LR catches, RoBERTa misses': cnt(L & ~R),
      'RoBERTa catches, DistilBERT misses': cnt(R & ~D), 'DistilBERT catches, RoBERTa misses': cnt(D & ~R)}
pd.DataFrame([dict(Quantity=k, Count=v, Pct_of_fake=round(v / pos * 100, 2)) for k, v in ov.items()]).to_csv(
    os.path.join(a.results, 'analysis_overlap.csv'), index=False)

def prec_at(p, r):
    pr, rc, _ = precision_recall_curve(y, p['y_prob']); return pr[np.where(rc >= r)[0][-1]]
grid = np.linspace(0.01, 0.25, 25)
rows = []
for k in ('DistilBERT', 'RoBERTa'):
    g = np.array([prec_at(P[k], r) - prec_at(P['TFIDF_LR'], r) for r in grid])
    rows.append(dict(Model=names[k], Recall_range='0.01-0.25', Mean_gap_vs_LR_pp=round(g.mean() * 100, 1),
                     Min_gap_pp=round(g.min() * 100, 1), Max_gap_pp=round(g.max() * 100, 1)))
pd.DataFrame(rows).to_csv(os.path.join(a.results, 'analysis_pr_gap.csv'), index=False)
for f in ('analysis_confusion_meanprob', 'analysis_topk', 'analysis_overlap', 'analysis_pr_gap'):
    print(f); print(pd.read_csv(os.path.join(a.results, f + '.csv')).to_string(index=False)); print()
