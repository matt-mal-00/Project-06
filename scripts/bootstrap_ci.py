"""Bootstrap 95% CIs (test-set resampling) and paired differences. Thresholds are chosen on the
validation split (max fake-class F1) and applied unchanged to the test set. Same logic and seed as notebook cell 10."""
import argparse, os
import numpy as np, pandas as pd
from sklearn.metrics import roc_auc_score, average_precision_score, f1_score, precision_recall_curve

ap = argparse.ArgumentParser()
ap.add_argument('--results', default='results'); ap.add_argument('--B', type=int, default=1000); ap.add_argument('--seed', type=int, default=42)
a = ap.parse_args()
M = ['TFIDF_LR', 'DistilBERT', 'RoBERTa']

def best_thr(y, p):
    pr, rc, th = precision_recall_curve(y, p)
    f1 = 2 * pr[:-1] * rc[:-1] / np.clip(pr[:-1] + rc[:-1], 1e-12, None)
    return float(th[int(np.argmax(f1))])

T = {m: np.load(os.path.join(a.results, f'{m}_predictions.npz')) for m in M}
V = {m: np.load(os.path.join(a.results, f'{m}_val_probs.npz')) for m in M}
thr = {m: best_thr(V[m]['y_true'], V[m]['y_prob']) for m in M}
y = T['RoBERTa']['y_true']; n = len(y)
rng = np.random.default_rng(a.seed)
boot = {m: {k: [] for k in ('ROC_AUC', 'PR_AUC', 'F1_valthr')} for m in M}
for _ in range(a.B):
    idx = rng.integers(0, n, n)
    for m in M:
        p = T[m]['y_prob'][idx]; yy = y[idx]
        boot[m]['ROC_AUC'].append(roc_auc_score(yy, p)); boot[m]['PR_AUC'].append(average_precision_score(yy, p))
        boot[m]['F1_valthr'].append(f1_score(yy, (p >= thr[m]).astype(int), zero_division=0))
q = lambda v: (np.percentile(v, 2.5), np.percentile(v, 97.5))
rows = [dict(Model=m, Metric=k, Mean=round(float(np.mean(v)), 4), CI_low=round(q(v)[0], 4), CI_high=round(q(v)[1], 4))
        for m in M for k, v in boot[m].items()]
pd.DataFrame(rows).to_csv(os.path.join(a.results, 'bootstrap_ci.csv'), index=False)
rows = []
for A_, B_ in [('RoBERTa', 'DistilBERT'), ('DistilBERT', 'TFIDF_LR'), ('RoBERTa', 'TFIDF_LR')]:
    for k in ('ROC_AUC', 'PR_AUC', 'F1_valthr'):
        d = np.array(boot[A_][k]) - np.array(boot[B_][k])
        rows.append(dict(Pair=f'{A_} - {B_}', Metric=k, Mean_diff=round(float(d.mean()), 4), CI_low=round(q(d)[0], 4), CI_high=round(q(d)[1], 4)))
pd.DataFrame(rows).to_csv(os.path.join(a.results, 'bootstrap_paired_diff.csv'), index=False)
print(pd.read_csv(os.path.join(a.results, 'bootstrap_ci.csv')).to_string(index=False)); print()
print(pd.read_csv(os.path.join(a.results, 'bootstrap_paired_diff.csv')).to_string(index=False))
