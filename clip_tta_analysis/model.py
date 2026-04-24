from __future__ import annotations
import torch, open_clip
from .utils import l2norm

PROMPTS = [
    'a photo of a {}.', 'a blurry photo of a {}.', 'a close-up photo of a {}.',
    'a bright photo of a {}.', 'a cropped photo of a {}.'
]

@torch.no_grad()
def build_clip(model_name='ViT-B-16', pretrained='openai', device='cuda'):
    model, _, preprocess = open_clip.create_model_and_transforms(model_name, pretrained=pretrained)
    tokenizer = open_clip.get_tokenizer(model_name)
    model.eval().to(device)
    for p in model.parameters(): p.requires_grad_(False)
    return model, tokenizer, preprocess

@torch.no_grad()
def make_text_features(model, tokenizer, classnames, device='cuda'):
    feats=[]
    for cname in classnames:
        texts=[p.format(cname) for p in PROMPTS]
        tok=tokenizer(texts).to(device)
        tf=model.encode_text(tok)
        tf=l2norm(tf.float(), -1).mean(0)
        feats.append(l2norm(tf, -1))
    return torch.stack(feats, 0)

@torch.no_grad()
def encode_image(model, images, device='cuda'):
    images=images.to(device)
    f=model.encode_image(images).float()
    return l2norm(f, -1)
