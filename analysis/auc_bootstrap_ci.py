"""S3b：EfficientNet-B0 AUC 的 95% 信賴區間（2026-12-01 追加，見 docs/補充分析_事先設計.md 修訂紀錄）

使用 02 已存的預測（類別權重＋資料增強，依病灶切分，種子 42 至 46），不重新訓練。
以病灶為單位重抽測試集 2,000 次（亂數種子 0），取第 2.5 與 97.5 百分位數。
重抽後缺少某一類別而無法計算 macro AUC 的樣本略過，略過次數記錄於輸出檔。

用法（在 Colab 掛載雲端硬碟後）：
  python analysis/auc_bootstrap_ci.py --base /content/drive/MyDrive/ham10000_project \
      --meta /path/to/HAM10000_metadata.csv --out results/supplementary
"""
import argparse, os
import numpy as np, pandas as pd
from sklearn.metrics import roc_auc_score

ap = argparse.ArgumentParser()
ap.add_argument('--base', required=True, help='雲端硬碟的 ham10000_project 資料夾')
ap.add_argument('--meta', required=True, help='HAM10000_metadata.csv')
ap.add_argument('--out', default='results/supplementary')
ap.add_argument('--n-boot', type=int, default=2000)
args = ap.parse_args()

CNN_DIR = os.path.join(args.base, 'results_final_cnn')
os.makedirs(args.out, exist_ok=True)
CLS = ['akiec', 'bcc', 'bkl', 'df', 'mel', 'nv', 'vasc']; MEL = 4
meta = pd.read_csv(args.meta).set_index('image_id')
rng = np.random.default_rng(0)


def aucs(y, p):
    mac = roc_auc_score(y, p, multi_class='ovr', average='macro', labels=list(range(7)))
    mel = roc_auc_score((y == MEL).astype(int), p[:, MEL])
    return mac, mel


rows = []
for s in range(42, 47):
    z = np.load(os.path.join(CNN_DIR, 'predictions', f'prob__cw-aug__lesion__seed{s}.npz'))
    ids, P = z['test_image_id'], z['test']
    y = np.array([CLS.index(d) for d in meta.loc[ids, 'dx']])
    les = meta.loc[ids, 'lesion_id'].values
    groups = {l: np.where(les == l)[0] for l in np.unique(les)}
    keys = np.array(list(groups))
    est = aucs(y, P)
    bs, skipped = [], 0
    for _ in range(args.n_boot):
        idx = np.concatenate([groups[l] for l in rng.choice(keys, len(keys), replace=True)])
        try:
            v = aucs(y[idx], P[idx])
        except ValueError:
            skipped += 1; continue
        if np.isnan(v).any():
            skipped += 1; continue
        bs.append(v)
    bs = np.array(bs)
    lo, hi = np.percentile(bs, 2.5, axis=0), np.percentile(bs, 97.5, axis=0)
    for k, name in enumerate(['macro AUC', '黑色素瘤 AUC']):
        rows.append({'種子': s, '指標': name, '測試影像數': len(y), 'AUC': round(est[k], 3),
                     '95% CI 下限': round(lo[k], 3), '95% CI 上限': round(hi[k], 3), '略過次數': skipped})
    print(s, f'macro {est[0]:.3f} [{lo[0]:.3f}, {hi[0]:.3f}]  mel {est[1]:.3f} [{lo[1]:.3f}, {hi[1]:.3f}]  skipped {skipped}')

df = pd.DataFrame(rows)
df.to_csv(os.path.join(args.out, 'S3b_auc_bootstrap_ci.csv'), index=False, encoding='utf-8-sig')
print(df)
