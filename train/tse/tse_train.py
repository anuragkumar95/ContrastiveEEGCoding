"""
Train the EEG-conditioned TSE (tse_model.EEGTSE) on the contrastive dataset, with the frozen EEG tower from a contrastive checkpoint.

  python train/tse/tse_train.py --enc_ckpt runs/joint_5s_3negs_sub-mat/best.pt --out_dir runs/tse_joint

Data: the dataset's own two-talker mixtures. Target = audio_pos (attended, gain-scaled), interferer = audio_int, mixture = their sum.
Swap augmentation (--swap, default on): the same mixture is also paired with `eeg_swap` (the subject's EEG while listening to the
interferer), whose target is audio_int. Same mixture, different EEG -> different output: the only way to fit both is to use the EEG.
Single GPU. Re-running the same command resumes from <out_dir>/last.pt.
"""
import argparse
import json
import math
import os
import sys
import time

import numpy as np
import torch
from torch.utils.data import DataLoader

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path[:0] = [ROOT, os.path.join(ROOT, "train", "contrastive")]   # repo root (Data, model), train/contrastive (config)

from config import Config
from Data.contrastive_dataset import BalancedSampler
from model.TRACE.tse_model import EEGTSE, load_eeg_tower, STFT


def si_sdr(est, ref, eps=1e-8):
    est, ref = est - est.mean(-1, keepdim=True), ref - ref.mean(-1, keepdim=True)
    proj = (est * ref).sum(-1, keepdim=True) / (ref.pow(2).sum(-1, keepdim=True) + eps) * ref
    return 10 * torch.log10(proj.pow(2).sum(-1) / ((est - proj).pow(2).sum(-1) + eps) + eps)


def spec_loss(S, target_wav, stft, c=0.3):
    """Power-law-compressed magnitude + complex L1 against the target's STFT."""
    T = stft(target_wav)
    mag = (S.abs().clamp_min(1e-8).pow(c) - T.abs().clamp_min(1e-8).pow(c)).abs().mean()
    cs, ct = S * S.abs().clamp_min(1e-8).pow(c - 1), T * T.abs().clamp_min(1e-8).pow(c - 1)
    return mag + (cs - ct).abs().mean()


def to_dev(b, dev):
    return {k: (v.to(dev, non_blocking=True) if torch.is_tensor(v) else v) for k, v in b.items()}


def make_pairs(b, swap):
    """(mixture, eeg, subject, target, valid): the attended pairs, plus the swapped pairs when `swap`."""
    mix, eeg, sub, tgt, ok = [b["mixture"]], [b["eeg"]], [b["subject"]], [b["audio_pos"]], [b["has_mix"]]
    if swap:
        mix.append(b["mixture"]); eeg.append(b["eeg_swap"]); sub.append(b["subject"]); tgt.append(b["audio_int"])
        ok.append(b["has_mix"] & b["has_swap"])
    return torch.cat(mix), torch.cat(eeg), torch.cat(sub).long(), torch.cat(tgt), torch.cat(ok)


@torch.no_grad()
def evaluate(model, loader, dev, max_batches):
    """SI-SDRi with the right EEG, and the EEG controls on the same mixtures:
       sdr_wrong : output with the interferer's EEG, scored against the ATTENDED source (should drop vs sdri)
       acc       : fraction of windows whose output (right EEG) is closer to the attended source than to the interferer"""
    model.eval()
    tot, n = {"sdri": 0.0, "sdr": 0.0, "sdr_wrong": 0.0, "acc": 0.0}, 0
    for i, b in enumerate(loader):
        if max_batches and i >= max_batches:
            break
        b = to_dev(b, dev)
        ok = b["has_mix"] & b["has_swap"]
        if not ok.any():
            continue
        mix, tgt, itf = b["mixture"][ok], b["audio_pos"][ok], b["audio_int"][ok]
        sub = b["subject"][ok].long()
        est = model(mix, b["eeg"][ok], sub)
        wrong = model(mix, b["eeg_swap"][ok], sub)
        s_att, s_int = si_sdr(est, tgt), si_sdr(est, itf)
        tot["sdr"] += s_att.sum().item(); tot["sdri"] += (s_att - si_sdr(mix, tgt)).sum().item()
        tot["sdr_wrong"] += si_sdr(wrong, tgt).sum().item(); tot["acc"] += (s_att > s_int).float().sum().item()
        n += int(ok.sum())
    return {k: v / max(n, 1) for k, v in tot.items()} | {"n": n}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--enc_ckpt", required=True, help="contrastive checkpoint (best.pt) holding the EEG tower and its config")
    ap.add_argument("--out_dir", required=True)
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--batch_size", type=int, default=8)
    ap.add_argument("--num_workers", type=int, default=4)
    ap.add_argument("--lr", type=float, default=5e-4)
    ap.add_argument("--wd", type=float, default=1e-2)
    ap.add_argument("--warmup", type=int, default=1000)
    ap.add_argument("--clip", type=float, default=5.0)
    ap.add_argument("--spec_w", type=float, default=10.0, help="weight of the spectral loss next to -SI-SDR (dB)")
    ap.add_argument("--swap", type=int, default=1)
    ap.add_argument("--amp", default="fp16", choices=["fp16", "bf16", "none"])
    ap.add_argument("--blocks", type=int, default=6)
    ap.add_argument("--C", type=int, default=256)
    ap.add_argument("--N", type=int, default=128)
    ap.add_argument("--H", type=int, default=128)
    ap.add_argument("--chunk", type=int, default=16)
    ap.add_argument("--steps_per_epoch", type=int, default=0, help="0 = the sampler's epoch length")
    ap.add_argument("--val_batches", type=int, default=100)
    a = ap.parse_args()

    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    os.makedirs(a.out_dir, exist_ok=True)
    ck = torch.load(a.enc_ckpt, map_location="cpu", weights_only=False)
    cfg = Config.from_dict(ck["config"])                          # data settings (map, 5 s windows, SNR, EEG norm, splits) = the encoder's
    cfg.data.batch_size, cfg.data.num_workers = a.batch_size, a.num_workers
    del ck
    torch.manual_seed(cfg.train.seed)

    train_ds = cfg.build_dataset("train")
    vsets = [(n or "val", cfg.build_dataset("val", only=[n] if n else None)) for n in (cfg.data.val_datasets or [None])]
    d = cfg.data
    if d.dataset_weights:
        ds_of = np.array([train_ds.m.dataset[r] for r, _ in train_ds.anchors])
        names = list(d.dataset_weights)
        sampler = BalancedSampler([np.flatnonzero(ds_of == n) for n in names], [d.dataset_weights[n] for n in names],
                                  d.epoch_anchors or len(train_ds), 0, 1, cfg.train.seed)
    else:
        sampler = None
    mk = lambda ds, s, tr: DataLoader(ds, a.batch_size, sampler=s, shuffle=tr and s is None, num_workers=a.num_workers,
                                      pin_memory=dev.type == "cuda", drop_last=tr, persistent_workers=a.num_workers > 0)
    train_loader = mk(train_ds, sampler, True)
    val_loaders = [(n, mk(ds, None, False)) for n, ds in vsets]

    tower, _ = load_eeg_tower(a.enc_ckpt, train_ds.eeg_sr, dev)
    model = EEGTSE(tower, d_eeg=cfg.model.d, C=a.C, N=a.N, H=a.H, K=a.chunk, n_blocks=a.blocks,
                   freeze_eeg=True).to(dev)                  # the EEG tower is always frozen
    stft = model.stft
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=a.lr, weight_decay=a.wd)
    spe = a.steps_per_epoch or len(train_loader)
    total = a.epochs * spe
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: (s + 1) / a.warmup if s < a.warmup
                                              else 0.5 * (1 + math.cos(math.pi * (s - a.warmup) / max(1, total - a.warmup))))
    amp_dtype = {"fp16": torch.float16, "bf16": torch.bfloat16, "none": None}[a.amp]
    use_amp = amp_dtype is not None and dev.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp and a.amp == "fp16")
    print(f"trainable params {sum(p.numel() for p in params) / 1e6:.2f}M | train anchors {len(train_ds)} | steps/epoch {spe} | "
          f"val {[(n, len(ds)) for n, ds in vsets]}", flush=True)

    last, best = os.path.join(a.out_dir, "last.pt"), os.path.join(a.out_dir, "best.pt")
    epoch, step, best_val = 0, 0, -1e9
    if os.path.exists(last):
        r = torch.load(last, map_location=dev, weights_only=False)
        model.load_state_dict(r["model"]); opt.load_state_dict(r["opt"]); sched.load_state_dict(r["sched"])
        scaler.load_state_dict(r["scaler"]); epoch, step, best_val = r["epoch"], r["step"], r["best_val"]
        print(f"resumed at epoch {epoch}", flush=True)
    json.dump(vars(a), open(os.path.join(a.out_dir, "args.json"), "w"), indent=1)
    logf = open(os.path.join(a.out_dir, "log.jsonl"), "a")

    for ep in range(epoch, a.epochs):
        train_ds.set_epoch(ep)
        if sampler is not None:
            sampler.set_epoch(ep)
        model.train()
        t0, run, cnt = time.time(), 0.0, 0
        for it, b in enumerate(train_loader):
            if it >= spe:
                break
            b = to_dev(b, dev)
            mix, eeg, sub, tgt, ok = make_pairs(b, bool(a.swap))
            if not ok.any():
                continue
            mix, eeg, sub, tgt = mix[ok], eeg[ok], sub[ok], tgt[ok]
            with torch.autocast(dev.type, dtype=amp_dtype, enabled=use_amp):
                est, S = model(mix, eeg, sub, return_spec=True)
            loss_sdr = -si_sdr(est.float(), tgt).mean()
            loss = loss_sdr + a.spec_w * spec_loss(S, tgt, stft)
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(params, a.clip)
            scaler.step(opt); scaler.update(); sched.step()
            step += 1
            run += float(loss_sdr); cnt += 1
            if step % 50 == 0:
                print(f"ep {ep} step {step} -si_sdr {run / cnt:.2f} lr {sched.get_last_lr()[0]:.2e}", flush=True)
                run, cnt = 0.0, 0
        val = {n: evaluate(model, vl, dev, a.val_batches) for n, vl in val_loaders}
        score = float(np.mean([v["sdri"] for v in val.values()]))
        rec = dict(epoch=ep, step=step, val=val, score=score, sec=time.time() - t0)
        logf.write(json.dumps(rec) + "\n"); logf.flush()
        print(json.dumps(rec), flush=True)
        state = dict(model=model.state_dict(), opt=opt.state_dict(), sched=sched.state_dict(), scaler=scaler.state_dict(),
                     epoch=ep + 1, step=step, best_val=max(best_val, score), args=vars(a), enc_ckpt=a.enc_ckpt)
        torch.save(state, last + ".tmp"); os.replace(last + ".tmp", last)
        if score > best_val:
            best_val = score
            torch.save(state, best + ".tmp"); os.replace(best + ".tmp", best)


if __name__ == "__main__":
    main()
