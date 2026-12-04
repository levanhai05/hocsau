"""Huấn luyện BARTpho (vinai/bartpho-syllable-base) cho bài toán sửa chính tả tiếng Việt.

Dùng chung dữ liệu data/train.jsonl, data/val.jsonl với train.py.

    python -u train_bartpho.py --limit 200 --epochs 1      # chạy thử nhanh (ghi vào thư mục smoke)
    python -u train_bartpho.py --epochs 3 --batch 8        # huấn luyện chính thức

Nếu bị CUDA out of memory: --batch 4 --accum 4, hoặc thêm --checkpointing.
Checkpoint tốt nhất (theo validation loss): checkpoints/bartpho
Lịch sử loss: results/bartpho_history.json
"""
import argparse
import json
import random
from contextlib import nullcontext
from pathlib import Path

import torch
from torch.utils.data import DataLoader
from tqdm import tqdm
from transformers import AutoModelForSeq2SeqLM, AutoTokenizer, get_linear_schedule_with_warmup

from train import rows

BASE = 'vinai/bartpho-syllable-base'
MAX_LEN = 256


def main(args):
    random.seed(42)
    torch.manual_seed(42)
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    smoke = args.limit > 0
    ckpt = Path('checkpoints/smoke/bartpho' if smoke else 'checkpoints/bartpho')
    res = Path('results/smoke' if smoke else 'results')
    ckpt.parent.mkdir(parents=True, exist_ok=True)
    res.mkdir(parents=True, exist_ok=True)
    history_path = res / 'bartpho_history.json'
    use_bf16 = device == 'cuda' and torch.cuda.is_bf16_supported()
    amp = lambda: torch.autocast('cuda', dtype=torch.bfloat16) if use_bf16 else nullcontext()
    print(f'Device: {device}; BF16: {use_bf16}; smoke test: {smoke}', flush=True)

    tok = AutoTokenizer.from_pretrained(BASE)
    model = AutoModelForSeq2SeqLM.from_pretrained(BASE).to(device)
    if args.checkpointing:
        model.gradient_checkpointing_enable()
        model.config.use_cache = False
    print(f'Parameters: {sum(p.numel() for p in model.parameters()):,}', flush=True)

    def collate(batch):
        x = tok([r['source'] for r in batch], padding=True, truncation=True, max_length=MAX_LEN, return_tensors='pt')
        y = tok([r['target'] for r in batch], padding=True, truncation=True, max_length=MAX_LEN, return_tensors='pt').input_ids
        y[y == tok.pad_token_id] = -100
        x.pop('token_type_ids', None)
        x['labels'] = y
        return x.to(device)

    training, validation = rows('train'), rows('val')
    if smoke:
        rng = random.Random(42)
        training = rng.sample(training, min(args.limit, len(training)))
        validation = rng.sample(validation, min(max(8, args.limit // 5), len(validation)))
    train_loader = DataLoader(training, batch_size=args.batch, shuffle=True, collate_fn=collate)
    val_loader = DataLoader(validation, batch_size=args.batch, collate_fn=collate)
    if not len(train_loader) or not len(val_loader):
        raise ValueError('Empty dataset')
    print(f'Train: {len(training)} | Val: {len(validation)}', flush=True)

    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)
    steps = args.epochs * -(-len(train_loader) // args.accum)
    sched = get_linear_schedule_with_warmup(opt, int(0.03 * steps), steps)

    history, best = [], float('inf')
    for epoch in range(args.epochs):
        model.train()
        total = 0.0
        opt.zero_grad(set_to_none=True)
        bar = tqdm(train_loader, desc=f'Train bartpho {epoch+1}/{args.epochs}', unit='batch')
        for step, batch in enumerate(bar, 1):
            group = min(args.accum, len(train_loader) - ((step - 1) // args.accum) * args.accum)
            with amp():
                loss = model(**batch).loss
            if not torch.isfinite(loss).item():
                raise RuntimeError(f'Non-finite loss at epoch {epoch+1}, batch {step}')
            (loss / group).backward()
            if step % args.accum == 0 or step == len(train_loader):
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()
                sched.step()
                opt.zero_grad(set_to_none=True)
            total += loss.item()
            bar.set_postfix(loss=f'{total/step:.4f}', refresh=False)

        model.eval()
        val_total = 0.0
        with torch.no_grad():
            for b in tqdm(val_loader, desc=f'Validation {epoch+1}', unit='batch'):
                with amp():
                    val_total += model(**b).loss.item()
        v = val_total / len(val_loader)
        record = {'epoch': epoch + 1, 'train_loss': total / len(train_loader), 'val_loss': v}
        history.append(record)
        print(record, flush=True)
        if v < best:
            best = v
            model.config.use_cache = True
            model.save_pretrained(ckpt)
            tok.save_pretrained(ckpt)
            if args.checkpointing:
                model.config.use_cache = False
            print(f'Best model saved in {ckpt}', flush=True)
        tmp = history_path.with_suffix('.tmp')
        tmp.write_text(json.dumps(history, indent=2), encoding='utf8')
        tmp.replace(history_path)


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--epochs', type=int, default=3)
    p.add_argument('--batch', type=int, default=8)
    p.add_argument('--accum', type=int, default=2)
    p.add_argument('--lr', type=float, default=5e-5)
    p.add_argument('--limit', type=int, default=0, help='Chạy thử với ít mẫu; ghi vào thư mục smoke')
    p.add_argument('--checkpointing', action='store_true', help='Tiết kiệm bộ nhớ GPU (chậm hơn)')
    args = p.parse_args()
    if min(args.epochs, args.batch, args.accum) < 1 or args.limit < 0:
        p.error('Invalid training arguments')
    main(args)
