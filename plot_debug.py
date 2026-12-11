# Mamba hit filter: for each seed cone, predict which hits belong to the track.
# Sequence per cone = seed hits first, then the other hits ordered by detector layer, then by d_phi.

import numpy as np
from sklearn.metrics import roc_auc_score, roc_curve, precision_recall_curve

from tqdm import tqdm
import matplotlib.pyplot as plt
import atlasify

# ---------------------------------------------------------------
# plotting and debug printing
# ---------------------------------------------------------------
def hit_miss_correlation(rows, probs_all, threshold):
    """Per cone: number of track hits vs missed hits (FN) and extra hits (FP). Prints correlations."""
    from scipy.stats import spearmanr, pearsonr
    n_true, n_miss, n_extra = [], [], []
    for r, p in zip(rows, probs_all):
        keep = ~np.asarray(r['is_seed'], dtype=bool)
        pred = (p > threshold)[keep]
        true = np.asarray(r['on_track'], dtype=bool)[keep]
        n_true.append(true.sum())
        n_miss.append((~pred & true).sum())
        n_extra.append((pred & ~true).sum())
    n_true, n_miss, n_extra = map(np.array, (n_true, n_miss, n_extra))

    for name, arr in (('missed hits (FN)', n_miss), ('extra hits (FP)', n_extra)):
        if arr.std() == 0 or n_true.std() == 0:
            print(f'{name}: constant values, correlation undefined')
            continue
        print(f'track hits vs {name}: pearson {pearsonr(n_true, arr)[0]:.3f}, spearman {spearmanr(n_true, arr)[0]:.3f}')

    # miss rate per number of track hits
    for n in np.unique(n_true):
        sel = n_true == n
        print(f'  {n:3d} track hits: {sel.sum():5d} cones, mean missed {n_miss[sel].mean():.3f}, '
              f'mean extra {n_extra[sel].mean():.3f}, fraction with a miss {(n_miss[sel] > 0).mean():.3f}')

def plot_rejection_vs_purity(scores, labels, out_base):
    """ATLAS-style background rejection vs. hit purity, swept over efficiency working points.
    scores/labels are flat arrays over the non-seed hits; saves <out_base>_rejection_vs_purity.{png,pdf}."""
    labels = np.asarray(labels, dtype=bool)
    n_neg = np.sum(~labels)
    if labels.sum() == 0 or n_neg == 0:
        print('skipping rejection vs purity plot: need both true and false hits')
        return None

    _, tpr, thresholds = roc_curve(labels, scores)
    working_points = np.arange(0.95, 0.998, 0.0001)

    purities, rejections, valid_wps = [], [], []
    for wp in tqdm(working_points, desc='Calculating rejection and purity'):
        reached = np.flatnonzero(tpr >= wp)
        if reached.size == 0:
            continue
        pred = scores >= thresholds[reached[0]]
        n_pred = pred.sum()
        if n_pred == 0:
            continue
        purities.append((pred & labels).sum() / n_pred)
        rejections.append((~pred & ~labels).sum() / n_neg)
        valid_wps.append(wp)

    if not valid_wps:
        print('skipping rejection vs purity plot: no valid working points')
        return None
    purities, rejections, valid_wps = map(np.array, (purities, rejections, valid_wps))
    print(f'Generated {len(valid_wps)} valid points')
    print(f'Purity range: [{purities.min():.4f}, {purities.max():.4f}]')
    print(f'Rejection range: [{rejections.min():.4f}, {rejections.max():.4f}]')

    fig, ax = plt.subplots(figsize=(8, 6))
    scatter = ax.scatter(purities, rejections, c=valid_wps, cmap='viridis', s=20, alpha=0.7, edgecolors='none')
    cbar = plt.colorbar(scatter, ax=ax, label='Efficiency (Working Point)')
    cbar.ax.tick_params(labelsize=12)

    # marker at the working point closest to 0.995 (the one used in analysis)
    working_point=0.99
    idx_marker = np.argmin(np.abs(valid_wps - working_point))
    wp_label = f'{valid_wps[idx_marker]:.4f}'.rstrip('0').rstrip('.')
    ax.scatter(purities[idx_marker], rejections[idx_marker], marker='x', s=200, linewidth=0.8,
               color='red', zorder=5, label=f'Working Point {wp_label}')
    print(f'0.99 working point: Purity={purities[idx_marker]:.4f}, Rejection={rejections[idx_marker]:.4f}')

    ax.set_xlabel('Track Purity (Precision)', fontsize=14)
    ax.set_ylabel('Background Rejection Rate', fontsize=14)
    ax.legend(loc='lower right', fontsize=12)
    ax.grid(True, alpha=0.3, linestyle='-', linewidth=0.5)

    atlasify.atlasify(
        atlas='ColliderML ttbar',
        subtext=r'$\sqrt{s}$ = 14 TeV' + '\n' + r'$\langle\mu\rangle$ = 0' + '\n' + r'Track $p_T \geq 2$ GeV'+ '\n' + r'Hit $p_T \geq 0$ GeV',
        font_size=14,
        sub_font_size=11,
        label_font_size=14,
    )
    ax.set_xlim([purities.min() - 0.05, purities.max() + 0.05])
    ax.set_ylim([rejections.min() - 0.005, rejections.max() + 0.005])

    plt.savefig(f'{out_base}_rejection_vs_purity990_pu200.png', dpi=300, bbox_inches='tight')
    plt.savefig(f'{out_base}_rejection_vs_purity990_pu200.pdf', format='pdf', bbox_inches='tight')
    plt.close(fig)
    print(f'Rejection vs. purity plot saved to {out_base}_rejection_vs_purity.png and .pdf')
    return purities, rejections, valid_wps

def plot_purity_vs_efficiency(scores, labels, out_base):
    """Purity (precision) vs. efficiency (recall) over all thresholds.
    Saves <out_base>_purity_vs_efficiency.{png,pdf}."""
    labels = np.asarray(labels, dtype=bool)
    if labels.sum() == 0 or (~labels).sum() == 0:
        print('skipping purity vs efficiency plot: need both true and false hits')
        return None

    purities, efficiencies, _ = precision_recall_curve(labels, scores)

    fig, ax = plt.subplots(figsize=(8, 6))
    ax.plot(purities, efficiencies, color='tab:blue', linewidth=1.5)

    ax.set_xlabel('Track Purity (Precision)', fontsize=14)
    ax.set_ylabel('Efficiency (Recall)', fontsize=14)
    ax.grid(True, alpha=0.3, linestyle='-', linewidth=0.5)

    atlasify.atlasify(
        atlas='ColliderML ttbar',
        subtext=r'$\sqrt{s}$ = 14 TeV' + '\n' + r'$\langle\mu\rangle$ = 0' + '\n' + r'Track $p_T \geq 2$ GeV'+ '\n' + r'Hit $p_T \geq 0$ GeV',
        font_size=14,
        sub_font_size=11,
        label_font_size=14,
    )

    plt.savefig(f'{out_base}_purity_vs_efficiency_pu200.png', dpi=300, bbox_inches='tight')
    plt.savefig(f'{out_base}_purity_vs_efficiency_pu200.pdf', format='pdf', bbox_inches='tight')
    plt.close(fig)
    print(f'Purity vs. efficiency plot saved to {out_base}_purity_vs_efficiency.png and .pdf')
    return purities, efficiencies

def plot_threshold_scan(scores, labels, out_base, thresholds=None):
    """Precision and recall vs. classification threshold, on the same axes.
    Uses precision_recall_curve and reads the values at the requested thresholds.
    Saves <out_base>_threshold_scan.{png,pdf}."""
    labels = np.asarray(labels, dtype=bool)
    if thresholds is None:
        thresholds = np.round(np.arange(0.3, 0.9001, 0.1), 2)
    if labels.sum() == 0:
        print('skipping threshold scan plot: no true hits')
        return None

    prec_curve, rec_curve, curve_th = precision_recall_curve(labels, scores)
    prec_curve, rec_curve = prec_curve[:-1], rec_curve[:-1]   # drop the final (precision=1, recall=0) point

    # curve_th is sorted ascending: take the first curve point with threshold >= th
    idx = np.clip(np.searchsorted(curve_th, thresholds, side='left'), 0, len(curve_th) - 1)
    precisions, recalls = prec_curve[idx], rec_curve[idx]
    for th, p, r in zip(thresholds, precisions, recalls):
        print(f'threshold {th:.1f}: precision {p:.4f}  recall {r:.4f}')

    fig, ax = plt.subplots(figsize=(8, 6))
    ax.plot(thresholds, precisions, marker='o', color='tab:blue', label='Precision')
    ax.plot(thresholds, recalls, marker='s', color='tab:red', label='Recall')
    ax.set_xlabel('Threshold', fontsize=14)
    ax.set_ylabel('Precision / Recall', fontsize=14)
    ax.set_xticks(thresholds)
    ax.legend(loc='lower left', fontsize=12)
    ax.grid(True, alpha=0.3, linestyle='-', linewidth=0.5)

    atlasify.atlasify(
        atlas='ColliderML ttbar',
        subtext=r'$\sqrt{s}$ = 14 TeV' + '\n' + r'$\langle\mu\rangle$ = 0' + '\n' + r'Track $p_T \geq 2$ GeV'+ '\n' + r'Hit $p_T \geq 0$ GeV',
        font_size=14,
        sub_font_size=11,
        label_font_size=14,
    )

    plt.savefig(f'{out_base}_threshold_scan_pu200.png', dpi=300, bbox_inches='tight')
    plt.savefig(f'{out_base}_threshold_scan_pu200.pdf', format='pdf', bbox_inches='tight')
    plt.close(fig)
    print(f'Threshold scan plot saved to {out_base}_threshold_scan.png and .pdf')
    return thresholds, precisions, recalls

def plot_roc(scores, labels, out_base):
    """ROC curve (TPR vs. FPR) with the AUC in the legend.
    Saves <out_base>_roc_pu200.{png,pdf}."""
    labels = np.asarray(labels, dtype=bool)
    if labels.sum() == 0 or (~labels).sum() == 0:
        print('skipping ROC plot: need both true and false hits')
        return None

    fpr, tpr, _ = roc_curve(labels, scores)
    auc = roc_auc_score(labels, scores)

    fig, ax = plt.subplots(figsize=(8, 6))
    ax.plot(fpr, tpr, color='tab:blue', linewidth=1.5, label=f'AUC = {auc:.4f}')
    ax.plot([0, 1], [0, 1], color='gray', linestyle='--', linewidth=1, label='Random')
    ax.set_xlabel('False Positive Rate', fontsize=14)
    ax.set_ylabel('True Positive Rate', fontsize=14)
    ax.legend(loc='lower right', fontsize=12)
    ax.grid(True, alpha=0.3, linestyle='-', linewidth=0.5)

    atlasify.atlasify(
        atlas='ColliderML ttbar',
        subtext=r'$\sqrt{s}$ = 14 TeV' + '\n' + r'$\langle\mu\rangle$ = 0' + '\n' + r'Track $p_T \geq 2$ GeV'+ '\n' + r'Hit $p_T \geq 0$ GeV',
        font_size=14,
        sub_font_size=11,
        label_font_size=14,
    )

    plt.savefig(f'{out_base}_roc_pu200.png', dpi=300, bbox_inches='tight')
    plt.savefig(f'{out_base}_roc_pu200.pdf', format='pdf', bbox_inches='tight')
    plt.close(fig)
    print(f'ROC plot saved to {out_base}_roc_pu200.png and .pdf')
    return fpr, tpr, auc
