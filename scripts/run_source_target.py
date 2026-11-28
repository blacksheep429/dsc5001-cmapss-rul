"""Member B: pooled FD001 + FD002 random forest, paired with A2."""
import argparse
import csv
import hashlib
import json
import platform
from importlib.metadata import version
from itertools import groupby
from statistics import mean, stdev

from cmapss_common import (
    PROJECT, RAW_DIR, MANIFEST, METRIC_FIELDS, PREDICTION_FIELDS,
    load_trajectories, read_target_samples, sample_rows, verify_inputs,
    official_endpoints, validation_endpoints, predict_endpoints,
    metrics_for, write_csv,
)
from run_baselines import fit, CONFIG, SUMMARY_FIELDS


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--phase', choices=['pilot', 'full'], default='pilot')
    args = parser.parse_args()
    config = json.loads(CONFIG.read_text(encoding='utf-8'))
    info = json.loads((PROJECT / 'results' / 'run_info.json').read_text(encoding='utf-8'))
    if digest(CONFIG) != info['config_sha256'] or digest(MANIFEST) != info['manifest_sha256']:
        raise ValueError('Config or manifest does not match baseline run_info.json')
    hashes = verify_inputs(RAW_DIR, config['data_sha256'], config['data_sha256'])
    window = config['features']['window']
    source = list(load_trajectories(RAW_DIR, 'FD001', 'train', window).values())
    target = load_trajectories(RAW_DIR, 'FD002', 'train', window)
    manifest = read_target_samples(MANIFEST)
    if manifest != sample_rows(target, config):
        raise ValueError('Target sampling manifest differs from frozen rules')
    groups = {key: list(rows) for key, rows in groupby(manifest, key=lambda r: (r['budget'], r['repeat']))}
    if args.phase == 'pilot':
        key = (config['pilot']['budget'], config['pilot']['repeat'])
        groups = {key: groups[key]}
    out = PROJECT / 'results' / 'source_target' / args.phase
    out.mkdir(parents=True, exist_ok=True)
    official = None
    if args.phase == 'full':
        official = official_endpoints(RAW_DIR, 'FD002', load_trajectories(RAW_DIR, 'FD002', 'test', window))
    val_metrics, val_preds, test_metrics, test_preds = [], [], [], []
    print(f'Source engines: {len(source)}; Target pool: {len(target)}; Groups: {len(groups)}', flush=True)
    for i, ((budget, repeat), rows) in enumerate(groups.items(), 1):
        train_ids = [r['engine_id'] for r in rows if r['role'] == 'train']
        val_ids = [r['engine_id'] for r in rows if r['role'] == 'validation']
        all_ids = [r['engine_id'] for r in rows]
        print(f'[{i}/{len(groups)}] n={budget}, repeat={repeat}: validation training', flush=True)
        model = fit(source + [target[j] for j in train_ids], config)
        endpoints = validation_endpoints(target, val_ids, config['validation_cutoff_fraction'])
        preds = predict_endpoints(model, endpoints, 'source_target', 'FD002', budget, repeat)
        val_preds.extend(preds)
        val_metrics.append(metrics_for(preds))
        print(f"  Validation MAE={val_metrics[-1]['mae']:.4f}, RMSE={val_metrics[-1]['rmse']:.4f}", flush=True)
        write_csv(out / 'validation_metrics.csv', METRIC_FIELDS, val_metrics)
        write_csv(out / 'predictions' / 'validation.csv', PREDICTION_FIELDS, val_preds)
        if official is not None:
            print('  Refitting with all sampled target engines for official test', flush=True)
            model = fit(source + [target[j] for j in all_ids], config)
            preds = predict_endpoints(model, official, 'source_target', 'FD002', budget, repeat)
            test_preds.extend(preds)
            test_metrics.append(metrics_for(preds))
            print(f"  Test MAE={test_metrics[-1]['mae']:.4f}, RMSE={test_metrics[-1]['rmse']:.4f}", flush=True)
            write_csv(out / 'metrics.csv', METRIC_FIELDS, test_metrics)
            write_csv(out / 'predictions' / 'source_target.csv', PREDICTION_FIELDS, test_preds)
    if official is not None:
        with (PROJECT / 'results' / 'metrics.csv').open(encoding='utf-8', newline='') as f:
            baseline = {(int(r['budget']), int(r['repeat'])): r for r in csv.DictReader(f)
                        if r['strategy'] == 'target_only' and r['eval_subset'] == 'FD002'}
        if set(baseline) != set(groups):
            raise ValueError('Baseline test groups do not match joint-training groups')
        paired, summary = [], []
        for r in test_metrics:
            key = (r['budget'], r['repeat'])
            a = baseline[key]
            if int(a['n_engines']) != r['n_engines']:
                raise ValueError(f'Unequal endpoint counts at {key}')
            paired.append(dict(budget=key[0], repeat=key[1], target_mae=float(a['mae']),
                               joint_mae=r['mae'], mae_gain=float(a['mae'])-r['mae'],
                               target_rmse=float(a['rmse']), joint_rmse=r['rmse'],
                               rmse_gain=float(a['rmse'])-r['rmse']))
        write_csv(out / 'paired_gains.csv', tuple(paired[0]), paired)
        gains = []
        for budget in config['budgets']:
            rows = [r for r in test_metrics if r['budget'] == budget]
            p = [r for r in paired if r['budget'] == budget]
            maes = [r['mae'] for r in rows]
            rmses = [r['rmse'] for r in rows]
            mg = [r['mae_gain'] for r in p]
            rg = [r['rmse_gain'] for r in p]
            summary.append(dict(budget=budget, n_runs=len(rows), mae_mean=mean(maes), mae_sd=stdev(maes),
                                rmse_mean=mean(rmses), rmse_sd=stdev(rmses)))
            gains.append(dict(budget=budget, n_runs=len(p), mae_gain_mean=mean(mg), mae_gain_sd=stdev(mg),
                              mae_positive_runs=sum(x>0 for x in mg), rmse_gain_mean=mean(rg),
                              rmse_gain_sd=stdev(rg), rmse_positive_runs=sum(x>0 for x in rg)))
            print(f'n={budget}: joint MAE={mean(maes):.4f}, RMSE={mean(rmses):.4f}; '
                  f'paired gains MAE={mean(mg):.4f}, RMSE={mean(rg):.4f}', flush=True)
        write_csv(out / 'source_target_summary.csv', SUMMARY_FIELDS, summary)
        write_csv(out / 'gain_summary.csv', tuple(gains[0]), gains)
    run_info = dict(phase=args.phase, config_sha256=digest(CONFIG), manifest_sha256=digest(MANIFEST),
                    data_sha256=hashes, python=platform.python_version(),
                    packages={name: version(name) for name in ('numpy','scikit-learn','scipy','joblib','threadpoolctl')})
    (out / 'run_info.json').write_text(json.dumps(run_info, indent=2)+'\n', encoding='utf-8')
    print(f'Completed. Results saved to {out}', flush=True)


if __name__ == '__main__':
    main()
