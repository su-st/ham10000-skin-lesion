"""圖 4-1：EfficientNet-B0（類別權重＋資料增強，依病灶切分）的 ROC 曲線
左：五個種子的黑色素瘤 ROC，右：種子 42 各類別一對多 ROC。使用 02 已存的預測，不重新訓練。
用法：python analysis/roc_figure.py --base /content/drive/MyDrive/ham10000_project --meta HAM10000_metadata.csv --out results/supplementary
"""
import argparse, os
import numpy as np, pandas as pd
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
from sklearn.metrics import roc_curve, roc_auc_score

ap = argparse.ArgumentParser()
ap.add_argument('--base', required=True); ap.add_argument('--meta', required=True)
ap.add_argument('--out', default='results/supplementary')
args = ap.parse_args()
CNN_DIR = os.path.join(args.base, 'results_final_cnn'); os.makedirs(args.out, exist_ok=True)
CLS = ['akiec', 'bcc', 'bkl', 'df', 'mel', 'nv', 'vasc']; MEL = 4
meta = pd.read_csv(args.meta).set_index('image_id')

def load(s):
    z = np.load(os.path.join(CNN_DIR, 'predictions', f'prob__cw-aug__lesion__seed{s}.npz'))
    return np.array([CLS.index(d) for d in meta.loc[z['test_image_id'], 'dx']]), z['test']

plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 9})
fig, (a1, a2) = plt.subplots(1, 2, figsize=(9, 4))
rows = []
for s in range(42, 47):
    y, p = load(s)
    fpr, tpr, _ = roc_curve(y == MEL, p[:, MEL]); auc = roc_auc_score(y == MEL, p[:, MEL])
    a1.plot(fpr, tpr, lw=1.2, label=f'Seed {s} (AUC = {auc:.3f})')
a1.set_title('(a) Melanoma, 5 seeds')
y, p = load(42)
for k, c in enumerate(CLS):
    fpr, tpr, _ = roc_curve(y == k, p[:, k]); auc = roc_auc_score(y == k, p[:, k])
    a2.plot(fpr, tpr, lw=1.2, label=f'{c} (AUC = {auc:.3f})'); rows.append({'類別': c, '種子 42 AUC': round(auc, 3)})
a2.set_title('(b) One-vs-rest by class, seed 42')
for a in (a1, a2):
    a.plot([0, 1], [0, 1], ls='--', lw=0.8, color='gray')
    a.set_xlabel('False positive rate (1 - specificity)'); a.set_ylabel('True positive rate (sensitivity)')
    a.set_xlim(0, 1); a.set_ylim(0, 1.01); a.legend(loc='lower right', fontsize=7.5, frameon=False); a.set_aspect('equal')
plt.tight_layout()
plt.savefig(os.path.join(args.out, 'fig4-1_roc_cnn.png'), dpi=300)
pd.DataFrame(rows).to_csv(os.path.join(args.out, 'S3c_auc_per_class_seed42.csv'), index=False, encoding='utf-8-sig')
print(pd.DataFrame(rows))
