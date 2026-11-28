"""Fine-tune UltraBERT-150M on ToxicChat (toxicity) with a class-weighted loss.

Optimiser settings follow the UltraBERT model card (AdamW, betas (0.9, 0.98),
eps 1e-6, weight decay 0.1, linear schedule with 5% warm-up). The checkpoint
with the best validation AUPRC is kept, and the F1-optimal decision threshold
is chosen on the same validation split.

Usage: python src/train.py --seed 42 --out runs/seed42
"""

import argparse
import json
import os
import random
import sys
import time

import numpy as np
import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer, get_linear_schedule_with_warmup

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import data  # noqa: E402
from metrics import best_f1_threshold, point_metrics  # noqa: E402


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def device():
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def length_grouped_order(lengths, bs, rng, mega=50):
    """Shuffle, sort by length within mega-batches of ``mega * bs``, then shuffle batch order
    (same scheme as HF ``group_by_length``) to reduce padding."""
    idx = rng.permutation(len(lengths))
    chunks = [idx[i:i + mega * bs] for i in range(0, len(idx), mega * bs)]
    batch_list = []
    for c in chunks:
        c = c[np.argsort([-lengths[j] for j in c], kind="stable")]
        batch_list += [c[i:i + bs] for i in range(0, len(c), bs)]
    rng.shuffle(batch_list)
    return batch_list


def batches(texts, labels, tok, bs, max_len, order=None):
    """Yield tokenised batches; ``order`` is a list of index arrays (defaults to sequential).
    Padding to a multiple of 64 bounds the number of distinct shapes (MPS recompiles per shape)."""
    if order is None:
        order = [np.arange(i, min(i + bs, len(texts))) for i in range(0, len(texts), bs)]
    for b in order:
        enc = tok([texts[j] for j in b], truncation=True, max_length=max_len, padding=True,
                  pad_to_multiple_of=64, return_tensors="pt")
        yield enc, torch.tensor([labels[j] for j in b]) if labels is not None else None


@torch.no_grad()
def predict(model, tok, texts, max_len, bs=64):
    """Positive-class probabilities. Inputs are sorted by length to minimise padding."""
    model.eval()
    dev = next(model.parameters()).device
    order = np.argsort([len(t) for t in texts])
    probs = np.empty(len(texts), dtype=np.float64)
    sorted_texts = [texts[i] for i in order]
    out = []
    for enc, _ in batches(sorted_texts, None, tok, bs, max_len):
        logits = model(**enc.to(dev)).logits.float()
        out.append(torch.softmax(logits, -1)[:, 1].cpu().numpy())
    probs[order] = np.concatenate(out)
    return probs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out", required=True)
    ap.add_argument("--lr", type=float, default=1e-5)
    ap.add_argument("--epochs", type=int, default=8)
    ap.add_argument("--batch_size", type=int, default=16)
    ap.add_argument("--max_len", type=int, default=512)
    ap.add_argument("--weight_decay", type=float, default=0.1)
    ap.add_argument("--warmup_ratio", type=float, default=0.05)
    ap.add_argument("--val_frac", type=float, default=0.1)
    ap.add_argument("--split_seed", type=int, default=0)
    args = ap.parse_args()

    os.makedirs(args.out, exist_ok=True)
    set_seed(args.seed)
    dev = device()

    train_df, val_df = data.toxicchat_train_val(args.val_frac, args.split_seed)
    tr_x, tr_y = train_df["text"].tolist(), train_df["label"].tolist()
    va_x, va_y = val_df["text"].tolist(), val_df["label"].to_numpy()

    # Inverse-frequency class weights: w_c = N / (C * N_c)
    counts = np.bincount(tr_y, minlength=2)
    class_weights = torch.tensor(len(tr_y) / (2 * counts), dtype=torch.float32, device=dev)

    tok = AutoTokenizer.from_pretrained(data.MODEL_ID, revision=data.MODEL_REVISION)
    model = AutoModelForSequenceClassification.from_pretrained(
        data.MODEL_ID, revision=data.MODEL_REVISION, num_labels=2, attn_implementation="sdpa",
    ).to(dev)

    no_decay = ("bias", "norm")
    groups = [
        {"params": [p for n, p in model.named_parameters() if not any(k in n.lower() for k in no_decay)],
         "weight_decay": args.weight_decay},
        {"params": [p for n, p in model.named_parameters() if any(k in n.lower() for k in no_decay)],
         "weight_decay": 0.0},
    ]
    opt = torch.optim.AdamW(groups, lr=args.lr, betas=(0.9, 0.98), eps=1e-6)
    steps_per_epoch = (len(tr_x) + args.batch_size - 1) // args.batch_size
    total = steps_per_epoch * args.epochs
    sched = get_linear_schedule_with_warmup(opt, int(args.warmup_ratio * total), total)
    loss_fn = torch.nn.CrossEntropyLoss(weight=class_weights)

    config = {**vars(args), "model": data.MODEL_ID, "model_revision": data.MODEL_REVISION,
              "dataset_revisions": data.REVISIONS, "toxicchat_config": data.TOXICCHAT_CONFIG,
              "n_train": len(tr_x), "n_val": len(va_x), "train_pos": int(counts[1]),
              "class_weights": class_weights.tolist(), "device": str(dev),
              "torch": torch.__version__, "transformers": __import__("transformers").__version__,
              "pooling": model.config.classifier_pooling, "total_steps": total,
              "batching": "length_grouped(mega=50), pad_to_multiple_of=64", "grad_clip": 1.0, "precision": "fp32"}
    json.dump(config, open(f"{args.out}/config.json", "w"), indent=2)
    print(json.dumps(config, indent=2), flush=True)

    rng = np.random.default_rng(args.seed)
    tr_len = [len(ids) for ids in tok(tr_x, truncation=True, max_length=args.max_len)["input_ids"]]
    history, best_auprc = [], -1.0
    for epoch in range(1, args.epochs + 1):
        model.train()
        t0, run_loss = time.time(), 0.0
        order = length_grouped_order(tr_len, args.batch_size, rng)
        for step, (enc, y) in enumerate(batches(tr_x, tr_y, tok, args.batch_size, args.max_len, order), 1):
            logits = model(**enc.to(dev)).logits
            loss = loss_fn(logits.float(), y.to(dev))
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
            opt.zero_grad(set_to_none=True)
            run_loss += loss.item()
            if step % 50 == 0:
                print(f"epoch {epoch} step {step}/{steps_per_epoch} loss {run_loss / step:.4f}", flush=True)

        p_val = predict(model, tok, va_x, args.max_len)
        m = point_metrics(va_y, p_val, 0.5)
        rec = {"epoch": epoch, "train_loss": run_loss / steps_per_epoch, "val_auprc": m["auprc"],
               "val_auroc": m["auroc"], "val_f1@0.5": m["f1"], "epoch_sec": time.time() - t0}
        history.append(rec)
        print(json.dumps(rec), flush=True)
        if m["auprc"] > best_auprc:
            best_auprc = m["auprc"]
            model.save_pretrained(f"{args.out}/best")
            tok.save_pretrained(f"{args.out}/best")
            np.save(f"{args.out}/val_probs.npy", p_val)
            best = {"best_epoch": epoch, "val_auprc": m["auprc"]}

    p_val = np.load(f"{args.out}/val_probs.npy")
    best["threshold_val_f1"] = best_f1_threshold(va_y, p_val)
    best["val_f1_at_tuned"] = point_metrics(va_y, p_val, best["threshold_val_f1"])["f1"]
    json.dump({"history": history, **best}, open(f"{args.out}/train_log.json", "w"), indent=2)
    print("BEST", json.dumps(best), flush=True)


if __name__ == "__main__":
    main()
