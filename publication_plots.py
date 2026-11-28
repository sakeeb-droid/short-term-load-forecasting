"""Publication plots for already-inferred probabilistic load forecasts.

Dependencies: numpy, pandas, matplotlib. No training, calibration or inference.
Predictions: {model_name: (N,H,Q)}. Truth: (N,H), (N,H,1), or a matching
{model_name: truth} dictionary; all models MUST share forecast origins/horizons.
Use inverse-transformed MW values, not differently scaled arrays.

Chronological plots select non-overlapping forecast origins. All diagnostic
scores use ALL origin/horizon pairs, equally weighted, unless explicitly stated.
These pairs are dependent; the module does not invent independent-sample CIs.
QL = ordinary pinball loss averaged equally over samples, horizons, quantiles.
AIS = mean central interval score at the SPECIFIED pair, NOT an average over
all interval levels. These quantities can differ from other metric conventions.
Quantile crossings are reported, never silently sorted. Reversed bounds for a
requested interval raise an error rather than producing negative interval widths.

Usage:
    report = make_publication_figures(
        y_true, {'TiDE': p_tide, 'TimeXer': p_timexer, 'Proposed': p_proposed},
        target_times=target_times, stride=1, start_window=0, n_windows=7,
        output_dir='figures_raw')
    display(report['metrics'], report['diagnostics'])
    import matplotlib.pyplot as plt
    plt.show()

Choose start_window from calendar criteria before comparing model errors.
For one forecast origin, use n_windows=1. target_times is optional (N,H)
actual target timestamps; without it the fan chart uses elapsed hours.
If arrays have different origins, align them by origin/target time BEFORE
calling this module. Equal shape or equal truth alone cannot prove alignment.
"""
from pathlib import Path
from collections.abc import Mapping
import warnings
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

QUANTILES = (0.05, 0.10, 0.25, 0.50, 0.75, 0.90, 0.95)
PAIRS = ((0.05, 0.95), (0.10, 0.90), (0.25, 0.75))
COLORS = ('#0072B2', '#D55E00', '#009E73', '#CC79A7', '#E69F00', '#56B4E9', '#444444')
STYLE = {'font.family': 'DejaVu Sans', 'font.size': 10, 'axes.titlesize': 11,
         'axes.labelsize': 10, 'axes.spines.top': False, 'axes.spines.right': False,
         'pdf.fonttype': 42, 'ps.fonttype': 42, 'savefig.bbox': 'tight'}


def _array(x):
    if hasattr(x, 'detach'):
        x = x.detach().cpu().numpy()
    return np.asarray(x, dtype=np.float64)


def _truth(x):
    x = _array(x)
    if x.ndim == 3 and x.shape[-1] == 1:
        x = x[..., 0]
    if x.ndim != 2 or min(x.shape) < 1 or not np.isfinite(x).all():
        raise ValueError('Truth must be finite, nonempty (N,H) or (N,H,1)')
    return x


def _qi(q, level):
    idx = np.flatnonzero(np.isclose(q, level, rtol=0, atol=1e-8))
    if len(idx) != 1:
        raise ValueError(f'Quantile {level} is missing or ambiguous')
    return int(idx[0])


def _validate(y_true, predictions, quantiles):
    if not isinstance(predictions, Mapping) or not predictions:
        raise ValueError('predictions must be a nonempty model-name dictionary')
    if any(not isinstance(name, str) for name in predictions):
        raise ValueError('Model names must be strings')
    q = np.asarray(quantiles, dtype=float)
    if q.ndim != 1 or len(q) < 2 or not np.isfinite(q).all() or np.any(np.diff(q) <= 0) or np.any((q <= 0) | (q >= 1)):
        raise ValueError('Quantiles must strictly increase inside (0,1)')
    _qi(q, 0.5)
    if isinstance(y_true, Mapping):
        if set(y_true) != set(predictions):
            raise ValueError('Truth/prediction dictionaries must have identical model names')
        y = _truth(y_true[next(iter(predictions))])
        for name in predictions:
            other = _truth(y_true[name])
            if other.shape != y.shape or not np.allclose(y, other, rtol=1e-6, atol=1e-5):
                raise ValueError(f'{name}: truth differs; align identical forecast origins and targets')
    else:
        y = _truth(y_true)
    preds, diagnostics = {}, []
    for name, values in predictions.items():
        p = _array(values)
        if p.shape != (*y.shape, len(q)) or not np.isfinite(p).all():
            raise ValueError(f'{name}: expected finite predictions {(*y.shape, len(q))}; got {p.shape}')
        rate = np.any(np.diff(p, axis=-1) < 0, axis=-1).mean()
        diagnostics.append({'Model': name, 'quantile_crossing_rate': rate})
        if rate:
            warnings.warn(f'{name}: {rate:.3%} of forecasts have quantile crossings; predictions are not sorted.', stacklevel=2)
        preds[name] = p
    return y, preds, q, pd.DataFrame(diagnostics)


def _pair(q, pair):
    lo, hi = map(float, pair)
    if not 0 < lo < hi < 1 or not np.isclose(lo + hi, 1):
        raise ValueError('Use a central interval, e.g. (0.05,0.95), (0.10,0.90), (0.25,0.75)')
    return _qi(q, lo), _qi(q, hi), hi - lo


def _interval(y, lower, upper, nominal):
    if lower.shape != y.shape or upper.shape != y.shape:
        raise ValueError('Interval bounds must match truth shape (N,H)')
    if not np.isfinite(lower).all() or not np.isfinite(upper).all() or np.any(lower > upper):
        raise ValueError('Interval bounds must be finite with lower <= upper. Inspect crossings; no automatic sorting is applied.')
    below, above = y < lower, y > upper
    width = upper - lower
    score = width + 2 / (1 - nominal) * (np.maximum(lower-y, 0) + np.maximum(y-upper, 0))
    return {'PICP': ~(below | above), 'MPIW': width, 'AIS': score,
            'below_lower': below, 'above_upper': above}


def _pinball(y, p, q):
    error = y[..., None] - p
    return np.maximum(q * error, (q - 1) * error)


def _save(fig, directory, name, formats=('pdf', 'png')):
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    for fmt in formats:
        fig.savefig(directory / f'{name}.{fmt}', dpi=300)


def _legend(fig, axes, n_models):
    handles, labels = np.ravel(axes)[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc='upper center', bbox_to_anchor=(0.5, 1.0),
               ncol=min(4, n_models + 1), frameon=False)
    rows = int(np.ceil(len(labels) / min(4, n_models + 1)))
    top = max(0.72, 1 - (0.18 + 0.22 * rows) / fig.get_figheight())
    fig.tight_layout(rect=(0, 0, 1, top))


def _grid(axes):
    for ax in np.ravel(axes):
        ax.grid(alpha=0.18)
        ax.set_axisbelow(True)


def _times(target_times, shape, step):
    if target_times is None:
        return None
    raw = np.asarray(target_times)
    if raw.shape != shape:
        raise ValueError(f'target_times must have shape {shape}')
    times = pd.to_datetime(raw.ravel(), utc=True, errors='raise').to_numpy(dtype='datetime64[ns]').reshape(shape)
    if np.isnat(times).any():
        raise ValueError('target_times contains missing timestamps')
    if shape[1] > 1 and np.any(np.diff(times, axis=1) != step):
        raise ValueError('Target steps are not regularly spaced; check time resolution/DST alignment')
    if shape[0] > 1 and np.any(np.diff(times[:, 0]) <= np.timedelta64(0, 'ns')):
        raise ValueError('Forecast windows must be in strictly chronological order')
    return times


def _fan_indices(y, times, stride, start, count, step):
    n, h = y.shape
    if not isinstance(start, (int, np.integer)) or not 0 <= start < n:
        raise ValueError('start_window is out of range')
    if not isinstance(count, (int, np.integer)) or count < 1:
        raise ValueError('n_windows must be a positive integer')
    if times is None:
        if h % stride:
            raise ValueError('Without timestamps, horizon must be divisible by stride for a continuous fan chart')
        idx = start + np.arange(count) * (h // stride)
        if idx[-1] >= n:
            raise ValueError('Not enough windows for the requested fan chart')
        # Check repeated target values where adjacent dataset windows overlap.
        if stride < h and n > 1 and not np.allclose(y[:-1, stride:], y[1:, :-stride], rtol=1e-6, atol=1e-5):
            raise ValueError('Overlapping truths disagree: verify stride, chronology, and dataset alignment')
    else:
        firsts = times[:, 0]
        desired = firsts[start] + np.arange(count) * h * step
        idx = np.searchsorted(firsts, desired)
        if np.any(idx >= n) or np.any(firsts[np.minimum(idx, n-1)] != desired):
            raise ValueError('Missing forecast origin needed for continuous non-overlapping fan chart')
    return idx


def make_publication_figures(y_true, predictions, *, quantiles=QUANTILES,
        interval_pairs=PAIRS, primary_pair=(0.05,0.95), target_times=None,
        stride=1, step_hours=1, start_window=0, n_windows=7,
        units='MW', output_dir='publication_figures', formats=('pdf','png')):
    """Create five comparison figures and four CSV tables; return figures/tables.

    Figures: identical-period fan panels; quantile/interval calibration;
    six horizon diagnostics; coverage/width scatter; quantile-specific losses.
    Fan chart uses n_windows non-overlapping H-step blocks, not all N windows.
    Metrics and diagnostics use the entire supplied evaluation set.
    Start at a midnight target window if plotting midnight-to-midnight forecasts.
    target_times are interpreted in UTC (convert local timestamps beforehand).
    Without timestamps, assumes a complete, chronological, regular stride dataset.
    """
    if not isinstance(stride, (int, np.integer)) or stride < 1 or not np.isfinite(step_hours) or step_hours <= 0:
        raise ValueError('stride must be positive integer; step_hours must be positive')
    y, preds, q, diagnostics = _validate(y_true, predictions, quantiles)
    pairs = tuple(tuple(p) for p in interval_pairs)
    if not pairs:
        raise ValueError('At least one interval pair is required')
    if tuple(primary_pair) not in pairs:
        raise ValueError('primary_pair must be one of interval_pairs')
    pair_info = {pair: _pair(q, pair) for pair in pairs}
    l, u, nominal = pair_info[tuple(primary_pair)]
    mid = _qi(q, 0.5)
    step = np.timedelta64(int(round(step_hours * 3600 * 1e9)), 'ns')
    times = _times(target_times, y.shape, step)
    idx = _fan_indices(y, times, stride, start_window, n_windows, step)
    n, h = y.shape
    colors = {name: COLORS[i % len(COLORS)] for i,name in enumerate(preds)}
    lines = ('-', '--', '-.', ':')
    styles = {name: lines[(i // len(COLORS)) % len(lines)] for i,name in enumerate(preds)}
    summary, by_horizon, calibration, metrics = [], [], [], {}
    # Compute all requested bounds first; refuse misleading negative widths.
    for name, p in preds.items():
        loss = _pinball(y,p,q)
        interval_data = {pair: _interval(y,p[...,li],p[...,ui],coverage)
                         for pair,(li,ui,coverage) in pair_info.items()}
        metrics[name] = {'loss': loss, 'intervals': interval_data}
        for pair,data in interval_data.items():
            row = {'Model':name, 'lower_quantile':pair[0], 'upper_quantile':pair[1],
                   'nominal_coverage':pair[1]-pair[0], 'QL':loss.mean(),
                   'median_MAE':np.abs(p[...,mid]-y).mean(),
                   'median_RMSE':np.sqrt(np.mean((p[...,mid]-y)**2))}
            row.update({key: values.mean() for key,values in data.items()})
            summary.append(row)
        for j,level in enumerate(q):
            calibration.append({'Model':name,'quantile':level,
                'observed':np.mean(y <= p[...,j]),'QL':loss[...,j].mean()})
        data=interval_data[tuple(primary_pair)]
        for j in range(h):
            row={'Model':name,'horizon':j+1,'lead_hours':(j+1)*step_hours,
                 'QL':loss[:,j,:].mean()}
            row.update({key: values[:,j].mean() for key,values in data.items()})
            by_horizon.append(row)
    summary=pd.DataFrame(summary); horizon=pd.DataFrame(by_horizon); calibration=pd.DataFrame(calibration)
    out=Path(output_dir); out.mkdir(parents=True,exist_ok=True)
    figures={}
    with plt.rc_context(STYLE):
        # 1. Same time period and identical y limits for all models.
        cols=min(2,len(preds)); rows=int(np.ceil(len(preds)/cols))
        fig,axes=plt.subplots(rows,cols,figsize=(6*cols,2.7*rows+0.6),sharex=True,sharey=True,squeeze=False)
        t=times[idx].ravel() if times is not None else np.arange(len(idx)*h)*step_hours
        shown_y=y[idx].ravel()
        for i,(name,p) in enumerate(preds.items()):
            ax=axes.flat[i]; shown=p[idx].reshape(-1,len(q))
            for k,pair in enumerate(sorted(pairs,key=lambda z:z[1]-z[0],reverse=True)):
                li,ui,cov=pair_info[pair]
                ax.fill_between(t,shown[:,li],shown[:,ui],color=colors[name],alpha=min(.13+.08*k,.6),linewidth=0)
            ax.plot(t,shown_y,color='#202020',lw=1.1,label='Actual')
            ax.plot(t,shown[:,mid],color=colors[name],lw=1.2,ls=styles[name],label='Median')
            ax.set_title(f'({chr(97+i)}) {name}',loc='left')
            ax.set_ylabel(f'Load ({units})')
            ax.set_xlabel('Target time (UTC)' if times is not None else 'Elapsed target time (hours)')
            for boundary in range(h,len(t),h):
                ax.axvline(t[boundary],color='0.5',lw=.5,ls=':',alpha=.5)
            if times is not None:
                locator=mdates.AutoDateLocator(minticks=3,maxticks=6)
                ax.xaxis.set_major_locator(locator)
                ax.xaxis.set_major_formatter(mdates.ConciseDateFormatter(locator))
        for ax in list(axes.flat)[len(preds):]: ax.set_visible(False)
        # Shared axes automatically use limits from every model and observed values.
        handles=[Line2D([],[],color='#202020',label='Actual'),Line2D([],[],color='0.5',label='Median')]
        for k,pair in enumerate(sorted(pairs,key=lambda z:z[1]-z[0],reverse=True)):
            handles.append(Patch(facecolor='0.4',alpha=min(.13+.08*k,.6),label=f'{100*(pair[1]-pair[0]):g}% PI'))
        fig.legend(handles=handles,loc='upper center',ncol=len(handles),frameon=False)
        _grid(axes); fig.tight_layout(rect=(0,0,1,1-.45/fig.get_figheight()))
        figures['01_forecast_panels']=fig
        # 2. Quantile calibration + central interval coverage at all levels.
        fig,axes=plt.subplots(1,2,figsize=(10.5,4.5))
        for name in preds:
            c=calibration[calibration.Model==name]; s=summary[summary.Model==name].sort_values('nominal_coverage')
            axes[0].plot(c['quantile'],c.observed,marker='o',ms=4,color=colors[name],ls=styles[name],label=name)
            axes[1].plot(s.nominal_coverage,s.PICP,marker='o',ms=4,color=colors[name],ls=styles[name],label=name)
        for ax in axes:
            ax.plot([0,1],[0,1],color='0.4',ls='--',lw=1,label='Ideal')
            ax.set(xlim=(0,1),ylim=(0,1))
        axes[0].set(xlabel='Nominal quantile',ylabel='Observed proportion: actual ≤ quantile',title='(a) Quantile calibration')
        axes[1].set(xlabel='Nominal interval coverage',ylabel='Empirical interval coverage (PICP)',title='(b) Interval coverage')
        _grid(axes); _legend(fig,axes,len(preds)); figures['02_calibration']=fig
        # 3. Coverage and both tails cannot be hidden by an overall QL average.
        fig,axes=plt.subplots(2,3,figsize=(12,7))
        specifications=[('QL',f'Mean pinball loss ({units})'),('AIS',f'Interval score ({units})'),
                        ('PICP','PICP'),('MPIW',f'Interval width ({units})'),
                        ('below_lower','Fraction below lower bound'),('above_upper','Fraction above upper bound')]
        for i,(metric,label) in enumerate(specifications):
            ax=axes.flat[i]
            for name in preds:
                d=horizon[horizon.Model==name]
                ax.plot(d.lead_hours,d[metric],color=colors[name],ls=styles[name],label=name)
            reference={'PICP':nominal,'below_lower':primary_pair[0],'above_upper':1-primary_pair[1]}.get(metric)
            if reference is not None: ax.axhline(reference,color='0.4',ls=':',lw=1)
            title = {'QL':'Mean quantile loss', 'AIS':f'{nominal:.0%} interval score',
                     'PICP':f'{nominal:.0%} interval coverage', 'MPIW':f'{nominal:.0%} interval width',
                     'below_lower':f'Below Q{primary_pair[0]:g}', 'above_upper':f'Above Q{primary_pair[1]:g}'}[metric]
            ax.set(xlabel='Forecast lead (hours)',ylabel=label,title=f'({chr(97+i)}) {title}')
            ticks=np.unique(np.r_[1,np.arange(4,h+1,4),h])*step_hours
            ax.set_xticks(ticks)
            if metric=='PICP':
                low=min(nominal,horizon.PICP.min()); high=max(nominal,horizon.PICP.max())
                margin=max(.015,.15*(high-low))
                ax.set_ylim(max(0,low-margin),min(1,high+margin))
            elif metric in ('below_lower','above_upper'): ax.set_ylim(bottom=0)
        _grid(axes); _legend(fig,axes,len(preds)); figures['03_horizon_diagnostics']=fig
        # 4. Labelled coverage-width points, with the nominal level explicit.
        fig,ax=plt.subplots(figsize=(7,4.8))
        primary=summary[np.isclose(summary.lower_quantile,primary_pair[0]) & np.isclose(summary.upper_quantile,primary_pair[1])]
        for i,row in enumerate(primary.itertuples()):
            ax.scatter(row.MPIW,row.PICP,color=colors[row.Model],s=50,label=row.Model)
            ax.annotate(row.Model,(row.MPIW,row.PICP),xytext=(6,6 if i%2==0 else -12),textcoords='offset points',fontsize=9)
        ax.axhline(nominal,color='0.4',ls='--',label=f'Nominal {nominal:.0%}')
        ax.set(xlabel=f'Mean prediction interval width ({units})',ylabel='PICP',title=f'{nominal:.0%} interval: coverage and width')
        ax.margins(x=.2,y=.2); _grid([ax]); fig.tight_layout(); figures['04_coverage_width']=fig
        # 5. Check whether total QL improvements include the tails.
        fig,ax=plt.subplots(figsize=(7,4.5))
        for name in preds:
            d=calibration[calibration.Model==name]
            ax.plot(d['quantile'],d.QL,marker='o',color=colors[name],ls=styles[name],label=name)
        ax.set(xlabel='Quantile level',ylabel=f'Mean pinball loss ({units})',xticks=q)
        _grid([ax]); _legend(fig,[ax],len(preds)); figures['05_loss_by_quantile']=fig
        for name,fig in figures.items(): _save(fig,out,name,formats)
    summary.to_csv(out/'metrics_by_interval.csv',index=False)
    horizon.to_csv(out/'metrics_by_horizon.csv',index=False)
    calibration.to_csv(out/'quantile_calibration_and_loss.csv',index=False)
    diagnostics.to_csv(out/'crossing_diagnostics.csv',index=False)
    return {'figures':figures,'metrics':summary,'horizon_metrics':horizon,
            'calibration':calibration,'diagnostics':diagnostics,'fan_window_indices':idx}


def plot_cqr_comparison(y_true, predictions, cqr_bounds, *, quantiles=QUANTILES,
        pair=(.05,.95), units='MW', output_dir='publication_figures', formats=('pdf','png')):
    """Compare raw vs ALREADY computed adaptive-CQR intervals at one pair.

    cqr_bounds = {name: (lower,upper)}; each bound has shape (N,H).
    All models must use identical evaluated origins and the same calibration
    protocol. Never fit or tune calibration on held-out future outcomes here.
    This function does NOT pretend that adjusted interval bounds supply a full
    recalibrated quantile distribution: no CQR QL is reported.
    """
    y,preds,q,_=_validate(y_true,predictions,quantiles)
    if set(cqr_bounds)!=set(preds): raise ValueError('Provide CQR bounds for every compared model')
    li,ui,nominal=_pair(q,pair)
    records=[]
    for name,p in preds.items():
        for method,(lo,hi) in (('Raw',(p[...,li],p[...,ui])),('Adaptive CQR',cqr_bounds[name])):
            data=_interval(y,_array(lo),_array(hi),nominal)
            records.append({'Model':name,'Method':method,'nominal_coverage':nominal,
                            **{key:arr.mean() for key,arr in data.items()}})
    table=pd.DataFrame(records)
    with plt.rc_context(STYLE):
        fig,axes=plt.subplots(1,3,figsize=(12,4.6))
        x=np.arange(len(preds)); w=.35
        for ax,metric,label in zip(axes,('PICP','MPIW','AIS'),('PICP',f'Width ({units})',f'Interval score ({units})')):
            for j,method in enumerate(('Raw','Adaptive CQR')):
                values=table[table.Method==method].set_index('Model').loc[list(preds),metric]
                ax.bar(x+(j-.5)*w,values,w,color='#0072B2' if j==0 else '#D55E00',label=method)
            ax.set(xticks=x,xticklabels=list(preds),ylabel=label)
            ax.tick_params(axis='x',rotation=25)
            if metric=='PICP':
                ax.axhline(nominal,color='0.3',ls='--',lw=1)
                ax.set_ylim(0,1)
        _grid(axes); _legend(fig,axes,2)
        _save(fig,output_dir,f'06_raw_vs_cqr_{nominal:.0%}',formats)
    table.to_csv(Path(output_dir)/f'raw_vs_cqr_{nominal:.0%}.csv',index=False)
    return fig,table


def plot_seed_comparison(seed_metrics, *, nominal_coverage=.9,
        units='MW', output_dir='publication_figures', formats=('pdf','png')):
    """Seed variability: individual runs plus mean +/- sample SD, NOT a CI.

    DataFrame columns: Model, Seed, QL, AIS, PICP, MPIW. Use the SAME predefined
    seed set, fixed splits and checkpoint-selection protocol for every model.
    Repeated runs with the same seed need separate Run IDs outside this helper.
    """
    data=pd.DataFrame(seed_metrics).copy()
    metrics=('QL','AIS','PICP','MPIW')
    if not {'Model','Seed',*metrics}.issubset(data): raise ValueError('Missing seed metric columns')
    if data.empty or data.duplicated(['Model','Seed']).any(): raise ValueError('Need exactly one row per model/seed')
    if not np.isfinite(data[list(metrics)].to_numpy(dtype=float)).all(): raise ValueError('Metrics must be finite')
    models=list(dict.fromkeys(data.Model))
    seed_sets=[set(data.loc[data.Model==name,'Seed']) for name in models]
    if any(s!=seed_sets[0] for s in seed_sets): raise ValueError('Compare the same predefined seeds for every model')
    if len(seed_sets[0])<2: raise ValueError('At least two runs per model are required to estimate SD')
    with plt.rc_context(STYLE):
        fig,axes=plt.subplots(2,2,figsize=(10,7))
        for ax,metric in zip(axes.flat,metrics):
            for i,name in enumerate(models):
                v=data.loc[data.Model==name,metric].to_numpy()
                ax.scatter(i+np.linspace(-.12,.12,len(v)),v,s=25,color=COLORS[i%len(COLORS)],alpha=.75)
                ax.errorbar(i,v.mean(),yerr=v.std(ddof=1),fmt='D',color='black',capsize=4,ms=4)
            if metric=='PICP': ax.axhline(nominal_coverage,color='0.4',ls='--')
            ax.set(xticks=np.arange(len(models)),xticklabels=models,
                   ylabel=metric if metric=='PICP' else f'{metric} ({units})')
            ax.tick_params(axis='x',rotation=20)
        _grid(axes)
        fig.suptitle('Individual seeds and mean ± standard deviation',fontsize=11)
        fig.tight_layout(rect=(0,0,1,.95)); _save(fig,output_dir,'07_seed_variation',formats)
    return fig
