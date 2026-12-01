"""ModernBERT on the 10-K holdings question (tenk/PREREG.md amendment 5). Runs on the laptop GPU.

    python tenk_finetune.py --data tenk_finetune_data.parquet --subsets subsets.json --model MODEL_DIR --out outputs

1. Tokenise every masked passage (first 8,192 tokens).
2. Memory check: one forward and backward pass on the longest passage.
3. Frozen arm: mean-pooled last hidden state of the unchanged model for all 754 firms -> outputs/frozen_embeddings.npz
   (the logistic regression is fitted on the Mac).
4. Fine-tuned arm: for n in all, 200, 100, 50, 25 and each of the 5 folds, train a fresh classifier on that fold's
   subset and score the held-out fold -> outputs/ft_n{n}_f{k}.csv (+ .json log). Finished runs are skipped on rerun.
Settings are fixed by the pre-registration; do not change them.
"""
import argparse, json, math, random, time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from transformers import AutoModel, AutoModelForSequenceClassification, AutoTokenizer, get_linear_schedule_with_warmup

MAX_LEN, LR, WD, ACCUM, WARMUP, CLIP, SEED = 8192, 3e-5, 0.01, 8, 0.10, 1.0, 0
DEVICE = "cuda"   # only the CPU smoke test on the Mac changes this
ORDER = ("all", "200", "100", "50", "25")


def epochs_for(n):
    return min(20, max(3, math.ceil(600 / n)))


def reset_mem():
    if DEVICE == "cuda": torch.cuda.reset_peak_memory_stats()


def peak_gb():
    return round(torch.cuda.max_memory_allocated() / 2**30, 2) if DEVICE == "cuda" else None


def seed_all(s=SEED):
    random.seed(s); np.random.seed(s); torch.manual_seed(s)
    if DEVICE == "cuda": torch.cuda.manual_seed_all(s)


def encode(tok, texts):
    out = []
    for t in texts:
        e = tok(t, truncation=True, max_length=MAX_LEN, return_tensors="pt")
        out.append((e["input_ids"], e["attention_mask"]))
    return out


def frozen(model_dir, enc, adsh, path):
    m = AutoModel.from_pretrained(model_dir, attn_implementation="sdpa").to(DEVICE).eval()
    vecs = []
    with torch.no_grad(), torch.autocast(DEVICE, dtype=torch.bfloat16):
        for ids, am in enc:
            h = m(input_ids=ids.to(DEVICE), attention_mask=am.to(DEVICE)).last_hidden_state.float()
            vecs.append(((h * am.to(DEVICE)[..., None]).sum(1) / float(am.sum())).squeeze(0).cpu().numpy())
    np.savez(path, adsh=np.array(adsh), emb=np.stack(vecs).astype(np.float32))
    del m
    if DEVICE == "cuda": torch.cuda.empty_cache()


def new_classifier(model_dir):
    seed_all()
    m = AutoModelForSequenceClassification.from_pretrained(model_dir, num_labels=2, attn_implementation="sdpa").to(DEVICE)
    m.gradient_checkpointing_enable()
    return m


def step(m, ids, am, label):
    with torch.autocast(DEVICE, dtype=torch.bfloat16):
        logits = m(input_ids=ids.to(DEVICE), attention_mask=am.to(DEVICE)).logits.float()
    return torch.nn.functional.cross_entropy(logits, torch.tensor([label], device=DEVICE))


def predict(m, enc_list):
    m.eval(); ps = []
    with torch.no_grad(), torch.autocast(DEVICE, dtype=torch.bfloat16):
        for ids, am in enc_list:
            ps.append(torch.softmax(m(input_ids=ids.to(DEVICE), attention_mask=am.to(DEVICE)).logits.float(), -1)[0, 1].item())
    return ps


def finetune(model_dir, enc, y, train_idx, test_idx):
    n, ep = len(train_idx), epochs_for(len(train_idx))
    total = math.ceil(n * ep / ACCUM)
    m = new_classifier(model_dir)
    opt = torch.optim.AdamW(m.parameters(), lr=LR, weight_decay=WD)
    sch = get_linear_schedule_with_warmup(opt, int(WARMUP * total), total)
    reset_mem(); t0 = time.time(); losses = []; k = 0
    m.train()
    for e in range(ep):
        order = np.random.default_rng([SEED, e]).permutation(train_idx)
        for i in order:
            loss = step(m, *enc[i], int(y[i])) / ACCUM
            loss.backward(); losses.append(loss.item() * ACCUM); k += 1
            if k % ACCUM == 0 or k == n * ep:
                torch.nn.utils.clip_grad_norm_(m.parameters(), CLIP)
                opt.step(); sch.step(); opt.zero_grad(set_to_none=True)
        print(f"    epoch {e + 1}/{ep}  mean loss {np.mean(losses[-n:]):.4f}  {time.time() - t0:.0f}s", flush=True)
    p = predict(m, [enc[i] for i in test_idx])
    info = {"n_train": n, "epochs": ep, "optimizer_steps": total, "seconds": round(time.time() - t0, 1),
            "peak_gb": peak_gb(), "final_epoch_loss": float(np.mean(losses[-n:]))}
    del m, opt
    if DEVICE == "cuda": torch.cuda.empty_cache()
    return p, info


def main():
    ap = argparse.ArgumentParser()
    for a in ("--data", "--subsets", "--model", "--out"):
        ap.add_argument(a, required=True)
    a = ap.parse_args()
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    d = pd.read_parquet(a.data); subsets = json.loads(Path(a.subsets).read_text())
    y, fold, adsh = d["h1_truth"].to_numpy(int), d["fold"].to_numpy(), d["adsh"].tolist()
    pos = {x: i for i, x in enumerate(adsh)}
    print("GPU:", torch.cuda.get_device_name(0) if DEVICE == "cuda" else DEVICE, "| torch", torch.__version__, flush=True)
    tok = AutoTokenizer.from_pretrained(a.model)
    enc = encode(tok, d["text_masked"].tolist())
    lens = np.array([e[0].shape[1] for e in enc])
    (out / "token_lengths.json").write_text(json.dumps({"median": float(np.median(lens)), "max": int(lens.max()),
                                                       "truncated_at_8192": int((lens >= MAX_LEN).sum()), "firms": len(lens)}))
    print(f"tokens: median {np.median(lens):.0f}, max {lens.max()}, truncated {int((lens >= MAX_LEN).sum())} of {len(lens)}", flush=True)

    if not (out / "memory_check.json").exists():
        m = new_classifier(a.model); reset_mem()
        i = int(lens.argmax()); step(m, *enc[i], int(y[i])).backward()
        mc = {"tokens": int(lens[i]), "peak_gb": peak_gb()}
        (out / "memory_check.json").write_text(json.dumps(mc)); print("memory check:", mc, flush=True)
        del m
        if DEVICE == "cuda": torch.cuda.empty_cache()

    if not (out / "frozen_embeddings.npz").exists():
        t0 = time.time(); frozen(a.model, enc, adsh, out / "frozen_embeddings.npz")
        print(f"frozen embeddings: {len(adsh)} firms, {time.time() - t0:.0f}s", flush=True)

    for n in ORDER:
        for k in range(5):
            f = out / f"ft_n{n}_f{k}.csv"
            if f.exists():
                continue
            tr = np.array(sorted(pos[x] for x in subsets[str(k)][n])); te = np.where(fold == k)[0]
            print(f"== fine-tune n={n} fold={k}: {len(tr)} training firms ({int(y[tr].sum())} holders), {len(te)} scored", flush=True)
            p, info = finetune(a.model, enc, y, tr, te)
            pd.DataFrame({"adsh": [adsh[i] for i in te], "p_holder": p}).to_csv(f, index=False)
            f.with_suffix(".json").write_text(json.dumps(info, indent=1)); print("   ", info, flush=True)
    print("all runs done", flush=True)


if __name__ == "__main__":
    main()
