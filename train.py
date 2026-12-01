import argparse
import json
import math
import random
from contextlib import nullcontext
from pathlib import Path

import torch
from torch import nn
from torch.utils.data import DataLoader
from torch.nn.utils.rnn import pad_sequence
from tqdm import tqdm
from models import Transformer, encode

BASE = 'google/byt5-small'


def rows(split):
    return [r for l in Path(f'data/{split}.jsonl').read_text(encoding='utf8').splitlines()
            if max(len((r := json.loads(l))['source'].encode()), len(r['target'].encode())) <= 510]


class LoRALinear(nn.Module):
    def __init__(self, base, rank=8, alpha=16):
        super().__init__()
        self.base = base
        self.scale = alpha / rank
        self.a = nn.Linear(base.in_features, rank, bias=False, device=base.weight.device)
        self.b = nn.Linear(rank, base.out_features, bias=False, device=base.weight.device)
        nn.init.kaiming_uniform_(self.a.weight, a=math.sqrt(5))
        nn.init.zeros_(self.b.weight)

    def forward(self, x):
        return self.base(x) + self.b(self.a(x)) * self.scale


def add_lora(model, rank):
    model.requires_grad_(False)
    names = [n for n, m in model.named_modules()
             if isinstance(m, nn.Linear) and n.rsplit('.', 1)[-1] in ('q', 'v')]
    if not names:
        raise RuntimeError('No attention q/v layers found')
    for name in names:
        parent, _, leaf = name.rpartition('.')
        module = model.get_submodule(parent)
        setattr(module, leaf, LoRALinear(getattr(module, leaf), rank, 2 * rank))
    return names


@torch.no_grad()
def save_merged(model, tok, names, path):
    # Export ordinary ByT5 weights, without changing the live adapters.
    state = model.state_dict()
    for name in names:
        layer = model.get_submodule(name)
        w = layer.base.weight.detach().cpu().float()
        a = layer.a.weight.detach().cpu().float()
        b = layer.b.weight.detach().cpu().float()
        state[name + '.weight'] = w + (b @ a) * layer.scale
        for suffix in ('.base.weight', '.a.weight', '.b.weight'):
            del state[name + suffix]
    state = {k: v.detach().cpu() for k, v in state.items()}
    old_cache = model.config.use_cache
    model.config.use_cache = True
    try:
        model.save_pretrained(path, state_dict=state, safe_serialization=True)
        tok.save_pretrained(path)
    finally:
        model.config.use_cache = old_cache


def train(args):
    random.seed(42)
    torch.manual_seed(42)
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    Path('checkpoints').mkdir(exist_ok=True)
    Path('results').mkdir(exist_ok=True)
    smoke = args.limit > 0
    root = Path('checkpoints/smoke' if smoke else 'checkpoints')
    results = Path('results/smoke' if smoke else 'results')
    root.mkdir(exist_ok=True)
    results.mkdir(exist_ok=True)
    history_path = results / f'{args.model}_history.json'
    history = []
    start_epoch = 0
    best = float('inf')
    resume_path = None
    if args.resume:
        if smoke or args.model != 'byt5':
            raise ValueError('--resume currently supports official ByT5 training only')
        if not history_path.is_file():
            raise FileNotFoundError(history_path)
        history = json.loads(history_path.read_text(encoding='utf8'))
        if not history:
            raise ValueError('Empty training history')
        start_epoch = int(history[-1]['epoch'])
        best = min(float(r['val_loss']) for r in history)
        resume_path = root / ('byt5' if float(history[-1]['val_loss']) == best else 'byt5_latest')
        if not (resume_path / 'config.json').is_file() or not (resume_path / 'model.safetensors').is_file():
            raise FileNotFoundError(f'Missing checkpoint: {resume_path}')
        if start_epoch >= args.epochs:
            print(f'Already completed {start_epoch} epochs; target={args.epochs}', flush=True)
            return
        print(f'Warm resume from {resume_path}; completed {start_epoch}/{args.epochs} epochs; new LoRA and optimizer', flush=True)
    use_bf16 = args.model == 'byt5' and device == 'cuda' and torch.cuda.is_bf16_supported()
    amp = lambda: torch.autocast('cuda', dtype=torch.bfloat16) if use_bf16 else nullcontext()
    print(f'Device: {device}; BF16: {use_bf16}; smoke test: {smoke}', flush=True)
    if args.model == 'transformer':
        model = Transformer().to(device)
        def collate(batch):
            return tuple(pad_sequence([torch.tensor(encode(r[k])) for r in batch], batch_first=True).to(device)
                         for k in ('source', 'target'))
        def loss(batch):
            s, t = batch
            return nn.functional.cross_entropy(model(s, t[:, :-1]).reshape(-1, 259), t[:, 1:].reshape(-1), ignore_index=0)
        def save():
            torch.save(model.state_dict(), root / 'transformer.pt')
        default_lr = 3e-4
        accum = args.accum or 1
    else:
        from transformers import AutoModelForSeq2SeqLM, AutoTokenizer
        source = str(resume_path) if resume_path is not None else BASE
        tok = AutoTokenizer.from_pretrained(source)
        model = AutoModelForSeq2SeqLM.from_pretrained(source, torch_dtype=torch.bfloat16 if use_bf16 else torch.float32).to(device)
        names = add_lora(model, args.rank)
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={'use_reentrant': False})
        model.config.use_cache = False
        def collate(batch):
            x = tok([r['source'] for r in batch], padding=True, return_tensors='pt')
            y = tok([r['target'] for r in batch], padding=True, return_tensors='pt').input_ids
            y[y == tok.pad_token_id] = -100
            x['labels'] = y
            return x.to(device)
        def loss(batch):
            return model(**batch).loss
        def save():
            save_merged(model, tok, names, root / 'byt5')
        default_lr = 3e-4
        accum = args.accum or 8
    params = [p for p in model.parameters() if p.requires_grad]
    print(f'Trainable parameters: {sum(p.numel() for p in params):,} / {sum(p.numel() for p in model.parameters()):,}', flush=True)
    opt = torch.optim.AdamW(params, lr=args.lr or default_lr)
    training, validation = rows('train'), rows('val')
    if smoke:
        rng = random.Random(42)
        training = rng.sample(training, min(args.limit, len(training)))
        validation = rng.sample(validation, min(max(8, args.limit // 5), len(validation)))
    train_loader = DataLoader(training, batch_size=args.batch, shuffle=True, collate_fn=collate)
    val_loader = DataLoader(validation, batch_size=args.batch, collate_fn=collate)
    if not len(train_loader) or not len(val_loader):
        raise ValueError('Empty dataset')
    for epoch in range(start_epoch, args.epochs):
        model.train()
        total = 0.0
        opt.zero_grad(set_to_none=True)
        bar = tqdm(train_loader, desc=f'Train {args.model} {epoch+1}/{args.epochs}', unit='batch')
        for step, batch in enumerate(bar, 1):
            group_size = min(accum, len(train_loader) - ((step - 1) // accum) * accum)
            with amp():
                l = loss(batch)
            if not torch.isfinite(l).item():
                raise RuntimeError(f'Non-finite loss at epoch {epoch+1}, batch {step}')
            (l / group_size).backward()
            if step % accum == 0 or step == len(train_loader):
                torch.nn.utils.clip_grad_norm_(params, 1.0)
                opt.step()
                opt.zero_grad(set_to_none=True)
            total += l.item()
            bar.set_postfix(loss=f'{total/step:.4f}', refresh=False)
        model.eval()
        val_total = 0.0
        with torch.no_grad():
            for b in tqdm(val_loader, desc=f'Validation {epoch+1}', unit='batch'):
                with amp():
                    val_total += loss(b).item()
        v = val_total / len(val_loader)
        record = {'epoch': epoch+1, 'train_loss': total/len(train_loader), 'val_loss': v}
        history.append(record)
        print(record, flush=True)
        if v < best:
            save()
            best = v
            print(f'Best model saved in {root}', flush=True)
        elif args.model == 'byt5':
            save_merged(model, tok, names, root / 'byt5_latest')
            print(f'Latest model saved in {root / "byt5_latest"}', flush=True)
        tmp = history_path.with_suffix('.tmp')
        tmp.write_text(json.dumps(history, indent=2), encoding='utf8')
        tmp.replace(history_path)


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--model', choices=['transformer', 'byt5'], required=True)
    p.add_argument('--epochs', type=int, default=5)
    p.add_argument('--batch', type=int, default=4)
    p.add_argument('--lr', type=float)
    p.add_argument('--rank', type=int, default=8)
    p.add_argument('--accum', type=int, default=None)
    p.add_argument('--limit', type=int, default=0, help='Smoke test only; separate output directory')
    p.add_argument('--resume', action='store_true', help='Warm start from last completed ByT5 epoch; epochs is total target, optimizer resets')
    args = p.parse_args()
    if min(args.epochs, args.batch, args.rank) < 1 or args.limit < 0 or (args.accum is not None and args.accum < 1):
        p.error('Invalid training arguments')
    train(args)
