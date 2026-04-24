from __future__ import annotations
from pathlib import Path
import shutil
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.decomposition import PCA
from .utils import softmax_np, entropy_np, rolling_mean, ensure_dir


def enrich_dataframe(df, logits):
    for m,z in logits.items():
        p=softmax_np(z)
        df[f'p_{m}']=p.argmax(1)
        df[f'conf_{m}']=p.max(1)
        df[f'entropy_{m}']=entropy_np(p)
        df[f'correct_{m}']=(df[f'p_{m}'].values==df['y'].values).astype(int)
    return df


def prediction_change_table(df):
    rows=[]
    for m in ['tda','ftta']:
        pc, pm = df.p_clip.values, df[f'p_{m}'].values
        cc, cm = df.correct_clip.values.astype(bool), df[f'correct_{m}'].values.astype(bool)
        changed = pm != pc
        bf = (~cc) & cm & changed
        hf = cc & (~cm) & changed
        unchanged_correct = (~changed) & cc
        unchanged_wrong = (~changed) & (~cc)
        rows.append(dict(method=m, change_rate=changed.mean(), beneficial_flips=bf.sum(), harmful_flips=hf.sum(),
                         net_correction=int(bf.sum()-hf.sum()), unchanged_correct=unchanged_correct.sum(),
                         unchanged_wrong=unchanged_wrong.sum()))
    return pd.DataFrame(rows)


def plot_prediction_change(df, out):
    tab=prediction_change_table(df); tab.to_csv(Path(out)/'prediction_change_table.csv', index=False)
    cats=['unchanged_correct','unchanged_wrong','beneficial_flips','harmful_flips']
    fig,ax=plt.subplots(figsize=(7,4))
    bottom=np.zeros(len(tab))
    for c in cats:
        ax.bar(tab.method, tab[c], bottom=bottom, label=c)
        bottom += tab[c].values
    ax.set_title('Prediction change buckets vs CLIP'); ax.set_ylabel('# samples'); ax.legend(fontsize=8)
    fig.tight_layout(); fig.savefig(Path(out)/'prediction_change_stacked.png', dpi=180); plt.close(fig)
    fig,ax=plt.subplots(figsize=(6,4))
    x=np.arange(len(tab)); w=.35
    ax.bar(x-w/2, tab.change_rate, width=w, label='change rate')
    ax2=ax.twinx(); ax2.bar(x+w/2, tab.net_correction, width=w, label='net correction')
    ax.set_xticks(x); ax.set_xticklabels(tab.method); ax.set_title('Change rate and net correction')
    ax.set_ylabel('fraction changed'); ax2.set_ylabel('BF - HF')
    fig.tight_layout(); fig.savefig(Path(out)/'change_rate_net_correction.png', dpi=180); plt.close(fig)
    return tab


def plot_entropy_confidence(df, out):
    methods=['clip','tda','ftta']
    ent=[df[f'entropy_{m}'].values for m in methods]
    fig,ax=plt.subplots(figsize=(7,4)); ax.boxplot(ent, labels=methods); ax.set_title('Entropy distributions'); ax.set_ylabel('entropy')
    fig.tight_layout(); fig.savefig(Path(out)/'entropy_boxplot.png', dpi=180); plt.close(fig)
    for status,val in [('correct',1),('wrong',0)]:
        data=[]; labels=[]
        for m in methods:
            mask=df[f'correct_{m}'].values==val
            if mask.sum(): data.append(df.loc[mask,f'entropy_{m}'].values); labels.append(m)
        fig,ax=plt.subplots(figsize=(7,4)); ax.boxplot(data, labels=labels); ax.set_title(f'Entropy for {status} predictions')
        fig.tight_layout(); fig.savefig(Path(out)/f'entropy_{status}_boxplot.png', dpi=180); plt.close(fig)
    fig,ax=plt.subplots(figsize=(7,4))
    for m in methods: ax.hist(df[f'conf_{m}'], bins=30, alpha=.45, label=m)
    ax.set_title('Confidence histogram'); ax.set_xlabel('max softmax probability'); ax.legend()
    fig.tight_layout(); fig.savefig(Path(out)/'confidence_histogram.png', dpi=180); plt.close(fig)


def add_rolling_and_plot(df, stream, out, window=50):
    for m in ['clip','tda','ftta']:
        stream[f'roll_acc_{m}']=rolling_mean(df[f'correct_{m}'].values, window)
        stream[f'roll_conf_{m}']=rolling_mean(df[f'conf_{m}'].values, window)
        stream[f'roll_entropy_{m}']=rolling_mean(df[f'entropy_{m}'].values, window)
    for metric,ylabel in [('roll_acc','rolling accuracy'),('roll_conf','rolling confidence'),('roll_entropy','rolling entropy')]:
        fig,ax=plt.subplots(figsize=(8,4))
        for m in ['clip','tda','ftta']: ax.plot(stream['i'], stream[f'{metric}_{m}'], label=m)
        ax.set_title(f'{ylabel} over stream'); ax.set_xlabel('sample index'); ax.set_ylabel(ylabel); ax.legend()
        fig.tight_layout(); fig.savefig(Path(out)/f'{metric}_trajectory.png', dpi=180); plt.close(fig)
    stream.to_csv(Path(out)/'stream_stats.csv', index=False)


def plot_internal_stats(stream, out):
    # FreeTTA
    fig,ax=plt.subplots(figsize=(8,4)); ax.plot(stream.i, stream.ftta_mean_drift); ax.set_title('FreeTTA class mean drift'); ax.set_xlabel('sample'); ax.set_ylabel('mean ||mu(t)-mu(0)||')
    fig.tight_layout(); fig.savefig(Path(out)/'ftta_mean_drift.png', dpi=180); plt.close(fig)
    fig,ax=plt.subplots(figsize=(8,4)); ax.plot(stream.i, stream.ftta_prior_entropy); ax.set_title('FreeTTA prior entropy H(pi)'); ax.set_xlabel('sample'); ax.set_ylabel('H(pi)')
    fig.tight_layout(); fig.savefig(Path(out)/'ftta_prior_entropy.png', dpi=180); plt.close(fig)
    fig,ax=plt.subplots(figsize=(8,4)); ax.plot(stream.i, stream.ftta_cov_trace); ax.set_title('FreeTTA covariance trace'); ax.set_xlabel('sample'); ax.set_ylabel('Tr(Sigma)')
    fig.tight_layout(); fig.savefig(Path(out)/'ftta_cov_trace.png', dpi=180); plt.close(fig)
    # TDA
    fig,ax=plt.subplots(figsize=(8,4)); ax.plot(stream.i, stream.tda_pos_cache_size, label='positive'); ax.plot(stream.i, stream.tda_neg_cache_size, label='negative'); ax.legend(); ax.set_title('TDA cache sizes'); ax.set_xlabel('sample'); ax.set_ylabel('entries')
    fig.tight_layout(); fig.savefig(Path(out)/'tda_cache_usage.png', dpi=180); plt.close(fig)
    fig,ax=plt.subplots(figsize=(8,4)); ax.plot(stream.i, rolling_mean(stream.tda_neg_gate_active, 50)); ax.set_title('TDA negative gate activation rate'); ax.set_xlabel('sample'); ax.set_ylabel('rolling activation rate')
    fig.tight_layout(); fig.savefig(Path(out)/'tda_negative_gate_activity.png', dpi=180); plt.close(fig)


def plot_disagreement(df, out):
    D=df.p_tda.values != df.p_ftta.values
    vals=[df.loc[D,'correct_tda'].mean() if D.sum() else np.nan, df.loc[D,'correct_ftta'].mean() if D.sum() else np.nan]
    pd.DataFrame([{'n_disagree':int(D.sum()), 'acc_tda_on_D':vals[0], 'acc_ftta_on_D':vals[1]}]).to_csv(Path(out)/'disagreement.csv', index=False)
    fig,ax=plt.subplots(figsize=(5,4)); ax.bar(['TDA','FreeTTA'], vals); ax.set_ylim(0,1); ax.set_title(f'Accuracy on TDA/FreeTTA disagreement set, n={D.sum()}')
    fig.tight_layout(); fig.savefig(Path(out)/'disagreement_accuracy.png', dpi=180); plt.close(fig)


def save_failure_examples(df, out, max_per_bucket=10):
    buckets={
      'clip_wrong_tda_wrong_ftta_correct': (df.correct_clip.eq(0)&df.correct_tda.eq(0)&df.correct_ftta.eq(1)),
      'clip_wrong_tda_correct_ftta_wrong': (df.correct_clip.eq(0)&df.correct_tda.eq(1)&df.correct_ftta.eq(0)),
      'clip_correct_tda_wrong_ftta_correct': (df.correct_clip.eq(1)&df.correct_tda.eq(0)&df.correct_ftta.eq(1)),
      'clip_correct_tda_correct_ftta_wrong': (df.correct_clip.eq(1)&df.correct_tda.eq(1)&df.correct_ftta.eq(0)),
      'all_wrong': (df.correct_clip.eq(0)&df.correct_tda.eq(0)&df.correct_ftta.eq(0)),
    }
    rows=[]
    base=Path(out)/'failure_examples'; ensure_dir(base)
    for name,mask in buckets.items():
        d=base/name; ensure_dir(d)
        sub=df[mask].head(max_per_bucket)
        for _,r in sub.iterrows():
            src=str(r.get('path',''))
            if src and Path(src).exists():
                dst=d/f"{int(r['idx']):06d}_y{int(r['y'])}_clip{int(r.p_clip)}_tda{int(r.p_tda)}_ftta{int(r.p_ftta)}{Path(src).suffix}"
                try: shutil.copy(src,dst)
                except Exception: pass
            rows.append({'bucket':name, **r.to_dict()})
    pd.DataFrame(rows).to_csv(base/'failure_examples_index.csv', index=False)


def plot_pca_logits(df, logits, out, max_arrows=1500):
    Z=np.concatenate([logits['clip'], logits['tda'], logits['ftta']], axis=0)
    XY=PCA(n_components=2, random_state=0).fit_transform(Z)
    n=len(df); pts={'clip':XY[:n], 'tda':XY[n:2*n], 'ftta':XY[2*n:]}
    rng=np.random.default_rng(0); ids=np.arange(n)
    if n>max_arrows: ids=rng.choice(ids, size=max_arrows, replace=False)
    fig,ax=plt.subplots(figsize=(9,7))
    for m,marker in [('clip','o'),('tda','^'),('ftta','s')]:
        correct=df[f'correct_{m}'].values.astype(bool)
        ax.scatter(pts[m][correct,0], pts[m][correct,1], s=8, marker=marker, alpha=.35, label=f'{m} correct')
        ax.scatter(pts[m][~correct,0], pts[m][~correct,1], s=8, marker=marker, alpha=.35, label=f'{m} wrong')
    for i in ids:
        ax.annotate('', xy=pts['tda'][i], xytext=pts['clip'][i], arrowprops=dict(arrowstyle='->', lw=.35, alpha=.20))
        ax.annotate('', xy=pts['ftta'][i], xytext=pts['clip'][i], arrowprops=dict(arrowstyle='->', lw=.35, alpha=.20))
    ax.set_title('PCA of final logits: CLIP → TDA / FreeTTA')
    ax.set_xlabel('PC1'); ax.set_ylabel('PC2'); ax.legend(fontsize=7, ncol=2)
    fig.tight_layout(); fig.savefig(Path(out)/'pca_logits_arrows.png', dpi=220); plt.close(fig)


def write_summary(df, change_tab, out, dataset):
    acc={m:df[f'correct_{m}'].mean() for m in ['clip','tda','ftta']}
    lines=[f'# Summary: {dataset}', '', '## Accuracy', '', '| method | accuracy | mean confidence | mean entropy |', '|---|---:|---:|---:|']
    for m in ['clip','tda','ftta']:
        lines.append(f"| {m} | {acc[m]:.4f} | {df[f'conf_{m}'].mean():.4f} | {df[f'entropy_{m}'].mean():.4f} |")
    lines += ['', '## Change analysis vs CLIP', '', change_tab.to_markdown(index=False), '',
              'Interpretation reminder: do not rank methods only by accuracy. Inspect harmful flips, entropy of wrong predictions, TDA cache growth/gate activity, FreeTTA mean/prior/covariance drift, and PCA arrows.']
    Path(out,'summary.md').write_text('\n'.join(lines))
