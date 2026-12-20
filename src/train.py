"""
Fine-tune the dual encoder with InfoNCE, then evaluate rank-1/rank-10 as a
search problem (a real sketch-matching deployment ranks a whole gallery, not
just one candidate).

    python train.py --data_root data/cufs --epochs 20

    # correctness check with a tiny synthetic identity set, no download/VGGFace2:
    python train.py --synthetic --epochs 20
"""
from __future__ import annotations

import argparse

import numpy as np
import torch
from torch.utils.data import DataLoader

from dataset import (CUFSDataset, InMemoryPairDataset, list_ids,
                      make_synthetic_dataset, person_split)
from model import DualEncoder, ToyEncoder, info_nce, rank_k


@torch.no_grad()
def embed_all(model, loader, device):
    s_embs, p_embs = [], []
    for s, p, _ in loader:
        s, p = s.to(device), p.to(device)
        se, pe = model(s, p)
        s_embs.append(se.cpu())
        p_embs.append(pe.cpu())
    return torch.cat(s_embs), torch.cat(p_embs)


def add_distractors(photo_emb: torch.Tensor, n_distractors: int, dim: int, rng: torch.Generator):
    """Add random unit vectors as distractor photos, closer to a real mugshot
    search than a tiny test gallery with only the true matches in it.
    """
    if n_distractors <= 0:
        return photo_emb
    distractors = torch.randn(n_distractors, dim, generator=rng)
    distractors = distractors / distractors.norm(dim=-1, keepdim=True)
    return torch.cat([photo_emb, distractors], dim=0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_root")
    ap.add_argument("--synthetic", action="store_true")
    ap.add_argument("--epochs", type=int, default=20)
    ap.add_argument("--batch_size", type=int, default=16)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--n_distractors", type=int, default=2000,
                     help="extra random photos added to the test gallery")
    ap.add_argument("--out", default="dual_encoder.pt")
    args = ap.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"

    if args.synthetic:
        sketches, photos, ids = make_synthetic_dataset(n_people=60, size=32)
        train_ids, test_ids = person_split(ids, test_fraction=0.3)
        id_to_idx = {pid: i for i, pid in enumerate(ids)}
        train_ds = InMemoryPairDataset(sketches[[id_to_idx[i] for i in train_ids]],
                                        photos[[id_to_idx[i] for i in train_ids]], train_ids)
        test_ds = InMemoryPairDataset(sketches[[id_to_idx[i] for i in test_ids]],
                                       photos[[id_to_idx[i] for i in test_ids]], test_ids)
        model = ToyEncoder(embed_dim=64).to(device)
        embed_dim = 64
    else:
        assert args.data_root, "--data_root is required unless --synthetic"
        ids = list_ids(args.data_root)
        train_ids, test_ids = person_split(ids)
        train_ds = CUFSDataset(args.data_root, train_ids, train=True)
        test_ds = CUFSDataset(args.data_root, test_ids, train=False)
        model = DualEncoder(embed_dim=512).to(device)
        embed_dim = 512

    print(f"train people: {len(train_ds)}  test people: {len(test_ds)}")
    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, drop_last=True)
    test_loader = DataLoader(test_ds, batch_size=args.batch_size, shuffle=False)

    opt = torch.optim.Adam(model.parameters(), lr=args.lr)

    for epoch in range(1, args.epochs + 1):
        model.train()
        total = 0.0
        for s, p, _ in train_loader:
            s, p = s.to(device), p.to(device)
            se, pe = model(s, p)
            loss = info_nce(se, pe)
            opt.zero_grad()
            loss.backward()
            opt.step()
            total += loss.item()
        print(f"epoch {epoch:3d}  loss={total/max(1,len(train_loader)):.3f}")

        if epoch % max(1, args.epochs // 5) == 0 or epoch == args.epochs:
            model.eval()
            s_emb, p_emb = embed_all(model, test_loader, device)
            metrics = rank_k(s_emb, p_emb)
            print(f"  [test gallery = true matches only, n={len(p_emb)}] {metrics}")

            gen = torch.Generator().manual_seed(0)
            p_emb_distractors = add_distractors(p_emb.clone(), args.n_distractors, embed_dim, gen)
            sim = s_emb @ p_emb_distractors.T
            true_sim = (s_emb * p_emb).sum(-1)
            beaten = (sim > true_sim[:, None]).sum(1)
            realistic = {f"rank-{k}": float((beaten < k).float().mean()) for k in (1, 5, 10)}
            print(f"  [test gallery = true matches + {args.n_distractors} distractors] {realistic}")

    torch.save(model.state_dict(), args.out)
    print(f"saved {args.out}")


if __name__ == "__main__":
    main()
