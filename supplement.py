"""Uncertainty for quantities the main script reports without an error bar.

Run after `analyze_phl.py tune` and `analyze_phl.py test`. It refits nothing
and makes no new modelling choice: it reads the saved fold scores and the saved
validation/test predictions.

1. Fold variability of the chronological-CV AP (mean, SD, min, max over 5 folds).
2. Operating points for M1, M4 and the random forest. Each threshold is chosen on
   September-October only, with the same pre-specified rule the main script used
   for the forest (minimise 5*FN + FP over 0.01..0.99). Test precision, recall,
   F1, alert rate and cost per flight get 1,500 whole-day bootstrap intervals,
   and paired cost differences against M1 use the same resampled days.
"""
import json
from pathlib import Path
import numpy as np

OUT = Path(__file__).parent / 'analysis_output'
SEED, REPS, RATIO = 42, 1500, 5
THRESHOLDS = np.round(np.arange(.01, 1, .01), 2)


def cost(y, p, t):
    return RATIO * np.sum((y == 1) & (p < t)) + np.sum((y == 0) & (p >= t))


def pick_threshold(y, p):
    return float(THRESHOLDS[int(np.argmin([cost(y, p, t) for t in THRESHOLDS]))])


def stats(y, alert):
    tp = np.sum(alert & (y == 1)); fp = np.sum(alert & (y == 0)); fn = np.sum(~alert & (y == 1))
    prec = tp / max(tp + fp, 1); rec = tp / max(tp + fn, 1)
    return {'precision': prec, 'recall': rec, 'f1': 2 * prec * rec / max(prec + rec, 1e-12),
            'alert_rate': alert.mean(), 'cost_per_flight': (RATIO * fn + fp) / len(y)}


def main():
    tune = json.loads((OUT / 'tuning.json').read_text(encoding='utf-8'))
    val = np.load(OUT / 'validation_predictions.npz')
    test = np.load(OUT / 'test_predictions.npz')
    res = {'cv_fold_ap': {}}

    def fold_summary(fold_ap):
        a = np.array(fold_ap)
        return {'mean': float(a.mean()), 'sd': float(a.std(ddof=1)), 'min': float(a.min()),
                'max': float(a.max()), 'folds': a.tolist()}

    for name, entry in tune['logistic'].items():
        chosen = next(g for g in entry['grid'] if g['C'] == entry['selected_C'])
        res['cv_fold_ap'][name] = fold_summary(chosen['fold_ap'])
    # (summaries are plain floats so json can write them)
    k = next(g for g in tune['kNN']['grid'] if g['k'] == tune['kNN']['selected_k'])
    res['cv_fold_ap']['kNN'] = fold_summary(k['fold_ap'])
    rf = next(g for g in tune['RF']['grid'] if g['max_depth'] == tune['RF']['selected_depth']
              and g['min_samples_leaf'] == tune['RF']['selected_leaf'])
    res['cv_fold_ap']['RF'] = fold_summary(rf['fold_ap'])

    models = ['M1', 'M4', 'RF']
    thr = {m: pick_threshold(val['Y'], val[m]) for m in models}
    assert thr['RF'] == tune['threshold']['selected'], 'forest threshold differs from frozen value'
    y = test['Y']
    days, inv = np.unique(test['DATE'], return_inverse=True)
    groups = [np.flatnonzero(inv == i) for i in range(len(days))]
    rng = np.random.default_rng(SEED)
    point = {m: stats(y, test[m] >= thr[m]) for m in models}
    draws = {m: {s: [] for s in point[m]} for m in models}
    dcost = {f'{m}-M1': [] for m in models if m != 'M1'}
    for _ in range(REPS):
        ix = np.concatenate([groups[i] for i in rng.integers(len(days), size=len(days))])
        cur = {m: stats(y[ix], test[m][ix] >= thr[m]) for m in models}
        for m in models:
            for s, v in cur[m].items():
                draws[m][s].append(v)
        for m in models:
            if m != 'M1':
                dcost[f'{m}-M1'].append(cur[m]['cost_per_flight'] - cur['M1']['cost_per_flight'])
    q = lambda v: [float(x) for x in np.quantile(v, [.025, .975])]
    res['operating_points'] = {m: {'threshold_from_validation': thr[m],
                                   **{s: {'value': float(point[m][s]), 'ci': q(draws[m][s])} for s in point[m]}}
                               for m in models}
    res['paired_cost_per_flight'] = {k: {'value': float(point[k.split('-')[0]]['cost_per_flight']
                                                        - point['M1']['cost_per_flight']), 'ci': q(v)}
                                     for k, v in dcost.items()}
    res['always_alert_cost_per_flight'] = float((y == 0).mean())
    res['never_alert_cost_per_flight'] = float(RATIO * (y == 1).mean())

    # Paired AP contrasts against the course baseline M1 that the main script
    # does not report (same day-resampling scheme, separate generator).
    from sklearn.metrics import average_precision_score as ap
    res['paired_ap_vs_M1'] = {}
    for period, data in [('validation', val), ('test', test)]:
        yy = data['Y']
        d, iv = np.unique(data['DATE'], return_inverse=True)
        gs = [np.flatnonzero(iv == i) for i in range(len(d))]
        r = np.random.default_rng(SEED)
        diffs = {m: [] for m in ['RF', 'kNN']}
        for _ in range(REPS):
            ix = np.concatenate([gs[i] for i in r.integers(len(d), size=len(d))])
            base = ap(yy[ix], data['M1'][ix])
            for m in diffs:
                diffs[m].append(ap(yy[ix], data[m][ix]) - base)
        res['paired_ap_vs_M1'][period] = {f'{m}-M1': {'value': float(ap(yy, data[m]) - ap(yy, data['M1'])),
                                                      'ci': q(v)} for m, v in diffs.items()}
    # Fold-level paired differences in chronological CV.
    f = res['cv_fold_ap']
    res['cv_fold_diff'] = {f'{m}-M1': (np.array(f[m]['folds']) - np.array(f['M1']['folds'])).tolist()
                           for m in ['M2', 'M3', 'M4', 'RF', 'kNN']}
    res['reps'] = REPS
    (OUT / 'supplement.json').write_text(json.dumps(res, indent=2), encoding='utf-8')
    print(json.dumps(res, indent=2))


if __name__ == '__main__':
    main()
