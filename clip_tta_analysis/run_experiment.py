from __future__ import annotations
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

from .utils import seed_everything, ensure_dir
from .datasets import build_dataset
from .model import build_clip, make_text_features, encode_image
from .methods import TDAAdapter, FreeTTAAdapter, TDAConfig, FreeTTAConfig
from .analysis import (enrich_dataframe, plot_prediction_change, plot_entropy_confidence,
    add_rolling_and_plot, plot_internal_stats, plot_disagreement, save_failure_examples,
    plot_pca_logits, write_summary)


def run_dataset(args, dataset_name, model, tokenizer, preprocess):
    out=Path(args.output_root)/dataset_name; ensure_dir(out)
    ds, classnames = build_dataset(dataset_name, args.data_root, preprocess, download=not args.no_download)
    loader=DataLoader(ds, batch_size=1, shuffle=False, num_workers=args.workers, pin_memory=True)
    text_features=make_text_features(model, tokenizer, classnames, args.device)
    logit_scale = model.logit_scale.exp().detach().float().to(args.device) if hasattr(model,'logit_scale') else torch.tensor(100., device=args.device)
    C,D=text_features.shape
    tda=TDAAdapter(C,D,TDAConfig(pos_threshold=args.tda_pos_threshold, neg_threshold=args.tda_neg_threshold,
                                max_cache_per_class=args.tda_max_cache, alpha_pos=args.tda_alpha_pos,
                                alpha_neg=args.tda_alpha_neg, beta=args.tda_beta))
    ftta=FreeTTAAdapter(text_features.detach().cpu(), FreeTTAConfig(ema=args.ftta_ema,
                                pseudo_threshold=args.ftta_threshold, lambda_gauss=args.ftta_lambda_gauss,
                                lambda_clip=args.ftta_lambda_clip))
    rows=[]; stream=[]; logits={'clip':[], 'tda':[], 'ftta':[]}
    for images,y,idx,path in tqdm(loader, desc=dataset_name):
        i=int(idx.item()); yy=int(y.item()); pth=path[0] if isinstance(path,(list,tuple)) else str(path)
        with torch.no_grad():
            f=encode_image(model, images, args.device)[0]
            z_clip=(logit_scale * (f @ text_features.T)).float()
            z_tda, tr_tda = tda.predict_update(f, z_clip)
            z_ftta, tr_ftta = ftta.predict_update(f, z_clip)
        logits['clip'].append(z_clip.detach().cpu().numpy())
        logits['tda'].append(z_tda.detach().cpu().numpy())
        logits['ftta'].append(z_ftta.detach().cpu().numpy())
        rows.append({'idx':i, 'path':pth, 'y':yy, 'label_name':classnames[yy]})
        stream.append({'i':len(rows)-1,
            'tda_pos_cache_size':tr_tda.pos_cache_size, 'tda_neg_cache_size':tr_tda.neg_cache_size,
            'tda_neg_gate_active':tr_tda.neg_gate_active,
            'ftta_prior_entropy':tr_ftta.prior_entropy, 'ftta_cov_trace':tr_ftta.cov_trace,
            'ftta_mean_drift':tr_ftta.mean_drift})
    logits={k:np.stack(v,0) for k,v in logits.items()}
    for k,v in logits.items(): np.save(out/f'logits_{k}.npy', v)
    df=pd.DataFrame(rows)
    df=enrich_dataframe(df, logits)
    df.to_csv(out/'samples.csv', index=False)
    stream=pd.DataFrame(stream)
    change_tab=plot_prediction_change(df,out)
    plot_entropy_confidence(df,out)
    add_rolling_and_plot(df,stream,out,args.rolling_window)
    plot_internal_stats(stream,out)
    plot_disagreement(df,out)
    save_failure_examples(df,out,args.max_failure_examples)
    plot_pca_logits(df,logits,out,args.pca_max_arrows)
    write_summary(df,change_tab,out,dataset_name)
    return {'dataset':dataset_name, 'n':len(df), 'classes':C,
            'acc_clip':df.correct_clip.mean(), 'acc_tda':df.correct_tda.mean(), 'acc_ftta':df.correct_ftta.mean()}


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--data-root', required=True)
    ap.add_argument('--datasets', nargs='+', default=['eurosat','pets','caltech101','dtd'])
    ap.add_argument('--output-root', default='outputs')
    ap.add_argument('--clip-model', default='ViT-B-16')
    ap.add_argument('--pretrained', default='openai')
    ap.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')
    ap.add_argument('--workers', type=int, default=4)
    ap.add_argument('--batch-size', type=int, default=1, help='Kept at 1 for true online stream analysis.')
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--no-download', action='store_true')
    ap.add_argument('--rolling-window', type=int, default=50)
    ap.add_argument('--max-failure-examples', type=int, default=10)
    ap.add_argument('--pca-max-arrows', type=int, default=1500)
    # TDA knobs
    ap.add_argument('--tda-pos-threshold', type=float, default=0.80)
    ap.add_argument('--tda-neg-threshold', type=float, default=0.35)
    ap.add_argument('--tda-max-cache', type=int, default=64)
    ap.add_argument('--tda-alpha-pos', type=float, default=2.0)
    ap.add_argument('--tda-alpha-neg', type=float, default=0.5)
    ap.add_argument('--tda-beta', type=float, default=5.0)
    # FreeTTA knobs
    ap.add_argument('--ftta-ema', type=float, default=0.02)
    ap.add_argument('--ftta-threshold', type=float, default=0.55)
    ap.add_argument('--ftta-lambda-gauss', type=float, default=2.0)
    ap.add_argument('--ftta-lambda-clip', type=float, default=1.0)
    args=ap.parse_args()
    seed_everything(args.seed); ensure_dir(args.output_root)
    model, tokenizer, preprocess = build_clip(args.clip_model, args.pretrained, args.device)
    results=[]
    for d in args.datasets:
        results.append(run_dataset(args,d,model,tokenizer,preprocess))
    pd.DataFrame(results).to_csv(Path(args.output_root)/'accuracy_all_datasets.csv', index=False)
    print(pd.DataFrame(results).to_string(index=False))

if __name__ == '__main__': main()
