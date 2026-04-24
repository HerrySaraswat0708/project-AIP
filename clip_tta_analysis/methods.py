from __future__ import annotations
from dataclasses import dataclass, asdict
import numpy as np
import torch
import torch.nn.functional as F
from .utils import l2norm

@dataclass
class TDAConfig:
    pos_threshold: float = 0.80
    neg_threshold: float = 0.35
    max_cache_per_class: int = 64
    alpha_pos: float = 2.0
    alpha_neg: float = 0.5
    beta: float = 5.0
    neg_gate_entropy_quantile: float = 0.75

@dataclass
class FreeTTAConfig:
    ema: float = 0.02
    pseudo_threshold: float = 0.55
    lambda_gauss: float = 2.0
    lambda_clip: float = 1.0
    init_var: float = 1.0
    eps: float = 1e-5

@dataclass
class MethodTrace:
    pos_cache_size: int = 0
    neg_cache_size: int = 0
    neg_gate_active: int = 0
    prior_entropy: float = np.nan
    cov_trace: float = np.nan
    mean_drift: float = np.nan

class TDAAdapter:
    """Training-free dynamic-adapter style local memory.

    Positive cache stores confident sample features under predicted labels.
    Negative cache stores low-confidence features as labels likely not to match.
    Cache logits are combined with frozen CLIP logits.
    """
    def __init__(self, num_classes:int, feat_dim:int, cfg:TDAConfig):
        self.C=num_classes; self.D=feat_dim; self.cfg=cfg
        self.pos=[[] for _ in range(num_classes)]
        self.neg=[[] for _ in range(num_classes)]
        self.entropies=[]
    def _cache_logits(self, f:torch.Tensor, cache, sign=1.0):
        device=f.device; scores=torch.zeros(self.C, device=device)
        for c, feats in enumerate(cache):
            if not feats: continue
            K=torch.stack(feats).to(device)  # M,D
            sim=(K @ f).clamp(-1,1)
            scores[c]=torch.exp(self.cfg.beta*(sim-1.0)).mean()
        return sign*scores
    @torch.no_grad()
    def predict_update(self, f:torch.Tensor, clip_logits:torch.Tensor):
        prob=clip_logits.softmax(-1); conf, pred=prob.max(-1); pred=int(pred.item()); conf=float(conf.item())
        ent=float(-(prob*prob.clamp_min(1e-12).log()).sum().item())
        self.entropies.append(ent)
        pos_logits=self._cache_logits(f, self.pos, +1.0)
        # activate negative cache mainly for high-entropy/uncertain samples
        gate = 0
        if len(self.entropies)>20:
            gate = int(ent >= np.quantile(self.entropies, self.cfg.neg_gate_entropy_quantile))
        neg_logits=self._cache_logits(f, self.neg, -1.0) if gate else torch.zeros_like(clip_logits)
        out=clip_logits + self.cfg.alpha_pos*pos_logits + self.cfg.alpha_neg*neg_logits
        # update after prediction to preserve online stream causality
        ff=f.detach().cpu()
        if conf >= self.cfg.pos_threshold:
            self.pos[pred].append(ff)
            self.pos[pred]=self.pos[pred][-self.cfg.max_cache_per_class:]
        if conf <= self.cfg.neg_threshold:
            # assign current feature as negative evidence for all classes except top prediction
            for c in range(self.C):
                if c == pred: continue
                self.neg[c].append(ff)
                self.neg[c]=self.neg[c][-self.cfg.max_cache_per_class:]
        trace=MethodTrace(pos_cache_size=sum(len(x) for x in self.pos), neg_cache_size=sum(len(x) for x in self.neg), neg_gate_active=gate)
        return out, trace

class FreeTTAAdapter:
    """Forward-only online EM/GDA-style adaptation.

    Maintains class means, shared diagonal covariance, and class priors using pseudo-label responsibilities.
    The CLIP text embeddings initialize class means, so the frozen CLIP prior remains an anchor.
    """
    def __init__(self, text_features:torch.Tensor, cfg:FreeTTAConfig):
        self.cfg=cfg
        self.mu0=l2norm(text_features.detach().float().cpu(), -1)
        self.mu=self.mu0.clone()
        self.C,self.D=self.mu.shape
        self.pi=torch.ones(self.C)/self.C
        self.var=torch.ones(self.D)*cfg.init_var
        self.t=0
    def _gaussian_logits(self, f_cpu:torch.Tensor):
        diff=f_cpu[None,:]-self.mu
        md=((diff*diff)/(self.var[None,:]+self.cfg.eps)).sum(-1)
        logp=torch.log(self.pi+self.cfg.eps)-0.5*md
        return logp
    @torch.no_grad()
    def predict_update(self, f:torch.Tensor, clip_logits:torch.Tensor):
        device=f.device; f_cpu=f.detach().float().cpu()
        g_logits=self._gaussian_logits(f_cpu).to(device)
        out=self.cfg.lambda_clip*clip_logits + self.cfg.lambda_gauss*g_logits
        prob=out.softmax(-1).detach().cpu()
        conf=float(prob.max().item())
        if conf >= self.cfg.pseudo_threshold:
            r=prob
            a=self.cfg.ema
            # update class priors
            self.pi=(1-a)*self.pi + a*r
            self.pi=self.pi/self.pi.sum().clamp_min(self.cfg.eps)
            # update class means by soft responsibilities
            for c in range(self.C):
                rc=float(r[c].item())
                if rc>1e-6:
                    self.mu[c]=(1-a*rc)*self.mu[c]+(a*rc)*f_cpu
            self.mu=l2norm(self.mu, -1)
            # shared diagonal covariance
            diff=f_cpu[None,:]-self.mu
            new_var=(r[:,None]*(diff*diff)).sum(0)
            self.var=(1-a)*self.var+a*new_var
        self.t+=1
        prior_entropy=float(-(self.pi*(self.pi+self.cfg.eps).log()).sum().item())
        cov_trace=float(self.var.sum().item())
        mean_drift=float(torch.norm(self.mu-self.mu0, dim=1).mean().item())
        trace=MethodTrace(prior_entropy=prior_entropy, cov_trace=cov_trace, mean_drift=mean_drift)
        return out, trace
