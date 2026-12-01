"""Q1: cross-series attention and comparison with lag correlations.

Run as a file, in a fresh process, so the pinned model snapshot is imported:
  python src/attention_analysis.py --source-root <snapshot> --source-ref <commit> \
      --checkpoint-dir checkpoints --checkpoint-kind locally_reproduced
The notebook notebooks/02_analysis.ipynb prepares the snapshot and runs this
script. Checkpoints and source snapshots stay in the ignored checkpoints/.

Attention rows are queries and columns are keys. A[65+, young] is attention
from the older query to the younger key, not the reverse. Attention is an
association within the model, not a temporal lag or evidence of transmission.
PyTorch reference: https://docs.pytorch.org/docs/2.9/generated/torch.nn.MultiheadAttention.html
"""
import argparse
import hashlib
from io import BytesIO
import json
from pathlib import Path
import platform
import subprocess
import sys

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[1]
AGES = ['age0_4', 'age5_24', 'age25_49', 'age50_64', 'age65plus']
AGE_LABELS = ['0–4', '5–24', '25–49', '50–64', '65+']
YOUNG = ['age0_4', 'age5_24']
FINAL_SETTINGS = dict(L=52, H=4, patch_len=4, d_model=128, n_heads=4, n_blocks=3,
                      d_ff=256, dropout=.2, lr=2e-4, weight_decay=.05,
                      batch_size=32, epochs=60, warmup=5, patience=20,
                      series='all', head='shared', include_covid=False,
                      no_cross=False, quantiles=False)


def validate_attention(weights):
    """Check (..., query, key) probabilities in evaluation mode."""
    weights = np.asarray(weights)
    if weights.ndim < 2 or weights.shape[-1] != weights.shape[-2]:
        raise ValueError('Attention must have square query/key dimensions')
    if not np.isfinite(weights).all() or np.any(weights < -1e-7):
        raise ValueError('Attention weights must be finite and nonnegative')
    if not np.allclose(weights.sum(axis=-1), 1, atol=1e-5):
        raise ValueError('Attention rows must sum to one; use model.eval()')


def attention_totals(values, mask):
    """Sum layer/window/patch/query/key arrays without over-weighting short batches."""
    values = np.asarray(values)
    if values.ndim != 5 or len(mask) != values.shape[1] or not np.asarray(mask).any():
        raise ValueError('Use a nonempty window mask matching a five-dimensional tensor')
    validate_attention(values)
    selected = values[:, np.asarray(mask, dtype=bool)]
    return selected.sum(axis=(1, 2)), selected.shape[1] * selected.shape[2]


def validate_settings(args, seed):
    if args.seed != seed or any(getattr(args, name, None) != value for name, value in FINAL_SETTINGS.items()):
        raise ValueError('Checkpoint does not use the final full-series point-model settings')


def age_attention(matrix, series):
    """Age-to-age mass: sum keys of an age, then average query series."""
    validate_attention(matrix)
    ages = [name.split('_', 1)[1] for name in series]
    result = np.empty((5, 5))
    for i, query_age in enumerate(AGES):
        queries = [k for k, age in enumerate(ages) if age == query_age]
        for j, key_age in enumerate(AGES):
            keys = [k for k, age in enumerate(ages) if age == key_age]
            if not queries or not keys:
                raise ValueError('All five age groups are required')
            result[i, j] = matrix[np.ix_(queries, keys)].sum(axis=1).mean()
    return result


def directional_attention(matrix, series):
    """Compare older-to-younger and reverse attention, by region and scope."""
    validate_attention(matrix)
    index = {name: i for i, name in enumerate(series)}
    regions = list(dict.fromkeys(name.split('_', 1)[0] for name in series))
    old = [index[f'{r}_age65plus'] for r in regions]
    rows = []
    for young in YOUNG:
        young_ids = [index[f'{r}_{young}'] for r in regions]
        for scope in ['within_region', 'all_regions']:
            forward, reverse = [], []
            for r, oi, yi in zip(regions, old, young_ids):
                f = matrix[oi, yi] if scope == 'within_region' else matrix[oi, young_ids].sum()
                b = matrix[yi, oi] if scope == 'within_region' else matrix[yi, old].sum()
                forward.append(float(f)); reverse.append(float(b))
                rows.append({'scope': scope, 'region': r, 'young_age': young,
                             'older_attends_younger': f, 'younger_attends_older': b,
                             'asymmetry': f-b})
            rows.append({'scope': scope, 'region': 'all', 'young_age': young,
                         'older_attends_younger': np.mean(forward),
                         'younger_attends_older': np.mean(reverse),
                         'asymmetry': np.mean(np.asarray(forward)-np.asarray(reverse))})
    return pd.DataFrame(rows)


def seed_summary(rows):
    """Keep layer, period, scope and region separate; summarize across seeds."""
    keys = ['period', 'layer', 'scope', 'region', 'young_age']
    if rows.duplicated(keys + ['seed']).any():
        raise ValueError('Repeated seed within an attention summary group')
    result = rows.groupby(keys, sort=False).agg(
        older_attends_younger_mean=('older_attends_younger', 'mean'),
        older_attends_younger_std=('older_attends_younger', 'std'),
        younger_attends_older_mean=('younger_attends_older', 'mean'),
        younger_attends_older_std=('younger_attends_older', 'std'),
        asymmetry_mean=('asymmetry', 'mean'), asymmetry_std=('asymmetry', 'std'),
        positive_seeds=('asymmetry', lambda x: int((x > 0).sum())),
        n_seeds=('seed', 'nunique'),
    ).reset_index()
    expected = rows.seed.nunique()
    if not result.n_seeds.eq(expected).all():
        raise ValueError('Missing seeds in an attention summary group')
    return result


def reference_csv(ref, path):
    return pd.read_csv(BytesIO(subprocess.check_output(['git', 'show', f'{ref}:{path}'], cwd=ROOT)))


def compare_lags(summary, ref):
    """Join within-region attention with Rahul's test-season lag summaries."""
    part = summary[(summary.period == 'all') & (summary.layer == 'all')
                   & (summary.scope == 'within_region')]
    regional = reference_csv(ref, 'results/tables/lag_correlation_by_region.csv')
    regional = regional[regional.period == 'test'].melt(
        id_vars=['period', 'region'], value_vars=YOUNG,
        var_name='young_age', value_name='median_lead_weeks',
    ).drop(columns='period')
    joined = part[part.region != 'all'].merge(regional, on=['region', 'young_age'], validate='one_to_one')
    if len(joined) != len(part[part.region != 'all']):
        raise ValueError('Some regions are missing lag results')
    overall = reference_csv(ref, 'results/tables/lag_correlation_summary.csv')
    overall = overall[(overall.period == 'test') & overall.age_group.isin(YOUNG)]
    overall = overall[['age_group', 'n', 'median_lag', 'share_leads', 'pooled_lag']].rename(
        columns={'age_group': 'young_age', 'n': 'n_region_seasons'}
    )
    pooled = part[part.region == 'all'].merge(overall, on='young_age', validate='one_to_one')
    return joined, pooled


def collect(checkpoints, source_root, seeds, published_ref):
    """Stream attention; weight every window and patch equally, not every batch."""
    if 'src' in sys.modules:
        raise ValueError('Run attention_analysis.py as a file in a fresh process')
    sys.path.insert(0, str(source_root))
    from src.train import load_model, load_split, to_rates
    matrices, records, validations = [], [], []
    series_order = periods = None
    counts_by_period = None
    for seed, checkpoint in zip(seeds, checkpoints):
        model, args = load_model(checkpoint, device='cpu')
        validate_settings(args, seed)
        (X, Y, woy), origins, df, scaler = load_split(args, 'test')
        if len(origins) != 206 or len(df.columns) != 55:
            raise ValueError('Expected 206 test windows over 55 series')
        series = list(df.columns)
        first_targets = df.index.to_numpy()[df.index.get_indexer(origins)+1]
        years = first_targets // 100 - (first_targets % 100 < 40)
        seasons = np.array([f'{y}-{(y+1)%100:02d}' for y in years])
        if series_order is None:
            series_order, periods = series, ['all'] + sorted(set(seasons))
        if series != series_order:
            raise ValueError('Checkpoint series order differs')
        sums, counts, forecasts = {}, {}, []
        model.eval()
        with torch.inference_mode():
            for start in range(0, len(X), 8):
                x, week = X[start:start+8], woy[start:start+8]
                predicted, attention = model(x, week, return_attention=True)
                if start == 0:
                    plain = model(x, week)
                    torch.testing.assert_close(predicted, plain, atol=1e-5, rtol=1e-4)
                forecasts.append(to_rates(predicted.numpy(), scaler))
                values = np.stack([weight.numpy() for weight in attention]).astype(np.float64)
                validate_attention(values)
                if values.shape[2] != 13:
                    raise ValueError('Expected 13 four-week patches')
                for period in periods:
                    mask = np.ones(len(x), dtype=bool) if period == 'all' else seasons[start:start+len(x)] == period
                    if not mask.any():
                        continue
                    total, number = attention_totals(values, mask)
                    sums[period] = sums.get(period, np.zeros_like(total)) + total
                    counts[period] = counts.get(period, 0) + number
        means = np.stack([sums[p]/counts[p] for p in periods])
        validate_attention(means)
        matrices.append(means)
        counts_by_period = counts
        for p, period in enumerate(periods):
            for layer in ['all'] + list(range(1, means.shape[1]+1)):
                matrix = means[p].mean(axis=0) if layer == 'all' else means[p, layer-1]
                rows = directional_attention(matrix, series)
                rows = rows.assign(seed=seed, period=period, layer=str(layer),
                                   n_windows=counts[period]//13)
                records.append(rows)
        rates = np.clip(np.concatenate(forecasts), 0, None)
        origin_positions = df.index.get_indexer(origins)
        truth = df.to_numpy()[origin_positions[:, None] + np.arange(1, 5)]
        np.testing.assert_allclose(scaler.inverse_transform(Y.numpy()), truth, atol=1e-5, rtol=1e-5)
        published = reference_csv(published_ref, f'results/predictions/transformer_s{seed}.csv')
        part = published[published.split == 'test'].sort_values(['origin_epiweek', 'horizon', 'series'])
        # Compare in the exact shared series order, independent of CSV row order.
        saved = published[published.split == 'test'].set_index(['origin_epiweek','horizon','series'])
        target_index = pd.MultiIndex.from_product([origins, range(1,5), series],
                                                  names=['origin_epiweek','horizon','series'])
        original = saved.loc[target_index, 'y_pred'].to_numpy().reshape(rates.shape)
        np.testing.assert_allclose(saved.loc[target_index, 'y_true'].to_numpy().reshape(truth.shape),
                                   truth, atol=1e-7, rtol=1e-7)
        error = rates - truth
        validations.append({
            'seed': seed, 'n_windows': len(X), 'n_forecasts': int(rates.size),
            'test_MAE': float(np.abs(error).mean()), 'test_RMSE': float(np.sqrt((error**2).mean())),
            'published_test_MAE': float(np.abs(part.y_pred-part.y_true).mean()),
            'mean_prediction_difference': float(np.abs(rates-original).mean()),
            'max_prediction_difference': float(np.abs(rates-original).max()),
            'checkpoint_sha256': hashlib.sha256(Path(checkpoint).read_bytes()).hexdigest(),
        })
        print(f'Collected seed {seed}: {len(X)} windows, {means.shape[1]} layers', flush=True)
    return np.stack(matrices), periods, series_order, pd.concat(records, ignore_index=True), pd.DataFrame(validations), counts_by_period


def plot_results(matrices, periods, series, pooled, by_region, figure_dir):
    figure_dir.mkdir(parents=True, exist_ok=True)
    n_seeds = len(matrices)
    # Every seed contributes equally after window/patch/layer averaging.
    full = matrices[:, periods.index('all')].mean(axis=1)
    heatmaps = np.stack([age_attention(matrix, series) for matrix in full])
    mean, spread = heatmaps.mean(axis=0), heatmaps.std(axis=0, ddof=1)
    fig, ax = plt.subplots(figsize=(7.8, 6.6))
    image = ax.imshow(mean, cmap='Blues', vmin=0, vmax=max(.3, mean.max()))
    ax.set_xticks(range(5), AGE_LABELS)
    ax.set_yticks(range(5), AGE_LABELS)
    ax.set(xlabel='Key age group (being attended to)', ylabel='Query age group (attending)',
           title='Cross-series attention by age group')
    for i in range(5):
        for j in range(5):
            ax.text(j,i,f'{mean[i,j]:.3f}\n± {spread[i,j]:.3f}',ha='center',va='center',
                    color='white' if mean[i,j] > .6*mean.max() else '#17232e',fontsize=10)
    fig.colorbar(image, ax=ax, shrink=.85, label='Attention mass (row sum = 1)')
    fig.text(.1,.035,f'Test windows and patches, all three layers; mean ± sample SD across {n_seeds} seeds.\n'
             'Locally reproduced final configuration. National and regional series are dependent.',fontsize=9)
    fig.subplots_adjust(left=.14,right=.88,bottom=.18,top=.9)
    fig.savefig(figure_dir/'q1_attention_heatmap.png',dpi=200)
    plt.close(fig)

    pooled = pooled.set_index('young_age').loc[YOUNG]
    positions=np.arange(2); width=.33
    fig, axes=plt.subplots(1,2,figsize=(11.5,4.8))
    axes[0].bar(positions-width/2,pooled.older_attends_younger_mean,width,
                yerr=pooled.older_attends_younger_std,capsize=4,color='#245ca6',label='65+ attends to younger')
    axes[0].bar(positions+width/2,pooled.younger_attends_older_mean,width,
                yerr=pooled.younger_attends_older_std,capsize=4,color='#cd691e',label='Younger attends to 65+')
    axes[0].set(xticks=positions,xticklabels=['0–4','5–24'],ylabel='Mean same-region attention weight',
                title='Model attention direction')
    axes[0].legend(frameon=False,fontsize=9)
    axes[1].bar(positions,100*pooled.share_leads,color=['#7a99bd','#d5a16b'],width=.6)
    for i,share in enumerate(pooled.share_leads):
        axes[1].text(i,100*share+2,f'{100*share:.0f}%',ha='center')
    axes[1].set(xticks=positions,xticklabels=['0–4','5–24'],ylim=(0,110),
                ylabel='Region-seasons with positive best lag (%)',title="Rahul's test-season lag check")
    for ax in axes:
        ax.spines[['top','right']].set_visible(False)
        ax.grid(axis='y',alpha=.2)
        ax.set_axisbelow(True)
    fig.suptitle('Q1: attention associations versus observed temporal leads',x=.08,ha='left',fontsize=13)
    fig.text(.08,.025,'Attention: reproduced checkpoints, mean ± SD over seeds (all layers). Lag check: 44 region-seasons.\n'
             'These are different measurements; attention is not a lag estimate or evidence of causal transmission.',fontsize=9)
    fig.subplots_adjust(left=.08,right=.98,top=.85,bottom=.23,wspace=.35)
    fig.savefig(figure_dir/'q1_attention_vs_lag.png',dpi=200)
    plt.close(fig)

    regions=list(dict.fromkeys(name.split('_',1)[0] for name in series))
    fig,ax=plt.subplots(figsize=(10,5.7))
    for age,offset,color,label in zip(YOUNG,[-.1,.1],['#245ca6','#cd691e'],['0–4','5–24']):
        rows=by_region[by_region.young_age==age].set_index('region').loc[regions]
        ax.errorbar(rows.asymmetry_mean,np.arange(len(regions))+offset,xerr=rows.asymmetry_std,
                    fmt='o',capsize=3,color=color,label=label)
    ax.axvline(0,color='#777',linestyle='--',linewidth=1)
    ax.set(yticks=np.arange(len(regions)),yticklabels=regions,
           xlabel='Attention(65+ → younger) − Attention(younger → 65+)',
           title='Within-region attention asymmetry by region')
    ax.invert_yaxis();ax.legend(title='Younger age',frameon=False)
    ax.spines[['top','right']].set_visible(False)
    fig.text(.1,.025,f'Positive: older query attends more to younger keys than the reverse. Mean ± SD across {n_seeds} reproduced seeds.',fontsize=9)
    fig.subplots_adjust(left=.1,right=.97,bottom=.16,top=.9)
    fig.savefig(figure_dir/'q1_attention_by_region.png',dpi=200)
    plt.close(fig)
    return mean,spread


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source-root',type=Path,required=True)
    parser.add_argument('--source-ref',required=True)
    parser.add_argument('--checkpoint-dir',type=Path,default=ROOT/'checkpoints')
    parser.add_argument('--checkpoint-pattern',default='q1_transformer_s{seed}.pt')
    parser.add_argument('--checkpoint-kind',choices=['provided','locally_reproduced'],required=True)
    parser.add_argument('--seeds',nargs='+',type=int,default=[0,1,2])
    parser.add_argument('--threads',type=int,default=3)
    args=parser.parse_args()
    torch.set_num_threads(args.threads)
    if len(set(args.seeds))!=len(args.seeds) or len(args.seeds)<2:
        parser.error('Use at least two unique seeds')
    checkpoints=[args.checkpoint_dir/args.checkpoint_pattern.format(seed=s) for s in args.seeds]
    for path in checkpoints:
        if not path.exists():
            parser.error(f'Missing checkpoint: {path}')
    source_ref=subprocess.check_output(['git','rev-parse',args.source_ref],cwd=ROOT,text=True).strip()
    matrices,periods,series,rows,validation,counts=collect(checkpoints,args.source_root,args.seeds,source_ref)
    table_dir=ROOT/'results/tables/q1';figure_dir=ROOT/'results/figures/q1'
    table_dir.mkdir(parents=True,exist_ok=True)
    rows.to_csv(table_dir/'attention_by_seed.csv',index=False)
    summary=seed_summary(rows)
    summary.to_csv(table_dir/'attention_summary.csv',index=False)
    by_region,pooled=compare_lags(summary,source_ref)
    by_region.to_csv(table_dir/'attention_vs_lag_by_region.csv',index=False)
    pooled.to_csv(table_dir/'attention_vs_lag_overall.csv',index=False)
    validation.to_csv(table_dir/'checkpoint_validation.csv',index=False)
    np.savez_compressed(table_dir/'attention_mean_matrices.npz',matrices=matrices,
                        seeds=np.asarray(args.seeds),periods=np.asarray(periods),series=np.asarray(series))
    mean,spread=plot_results(matrices,periods,series,pooled,by_region,figure_dir)
    heat=pd.DataFrame([{'query_age':q,'key_age':k,'attention_mean':mean[i,j],'attention_std':spread[i,j]}
                       for i,q in enumerate(AGES) for j,k in enumerate(AGES)])
    heat.to_csv(table_dir/'attention_age_heatmap.csv',index=False)
    histories = []
    for seed in args.seeds:
        path = table_dir/f'reproduction_history_s{seed}.csv'
        if args.checkpoint_kind == 'locally_reproduced' and path.exists():
            history = pd.read_csv(path)
            best = history.loc[history.val_mae.idxmin()]
            histories.append({'seed':seed,'file':path.name,'epochs_run':len(history),
                              'best_epoch':int(best.epoch),'best_validation_MAE':float(best.val_mae),
                              'sha256':hashlib.sha256(path.read_bytes()).hexdigest()})
    metadata={
        'source_commit':source_ref,'checkpoint_kind':args.checkpoint_kind,'seeds':args.seeds,
        'configuration':FINAL_SETTINGS,
        'checkpoint_hashes':validation[['seed','checkpoint_sha256']].to_dict('records'),
        'reproduction_histories':histories,
        'python':platform.python_version(),'torch':torch.__version__,'device':'cpu','threads':args.threads,
        'source_hashes':{name:hashlib.sha256((args.source_root/name).read_bytes()).hexdigest()
                         for name in ['src/model.py','src/train.py','src/data.py','data/processed/ili_age_region.csv']},
        'analysis_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        'attention_axes':'layer, window, patch, query series, key series; heads averaged by the model',
        'averaging':'Equal windows and patches, then equal layers; mean and sample SD across seeds',
        'period_assignment':'Season of first target week; each forecast window counted once',
        'window_counts':{p:c//13 for p,c in counts.items()},'series':series,
        'limitations':['Attention is not causal transmission or a direct estimate of temporal lead.',
                      'Heads are averaged; averaged layer associations need not equal forecast feature importance.',
                      'Overlapping windows and the national/HHS series are not independent observations.',
                      'Locally reproduced checkpoints can differ from published weights; see checkpoint_validation.csv.'],
    }
    (table_dir/'analysis_manifest.json').write_text(json.dumps(metadata,indent=2)+'\n')
    print(pooled[['young_age','older_attends_younger_mean','younger_attends_older_mean',
                  'asymmetry_mean','asymmetry_std','positive_seeds','share_leads']].to_string(index=False))


if __name__=='__main__':
    main()
