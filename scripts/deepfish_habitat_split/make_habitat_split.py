"""Habitat-grouped train/val/test split for the DeepFish *Segmentation* subset.

Every habitat (all its clips, fish and empty) goes to exactly one split, so no
scene/background is shared between splits.

Procedure (fully deterministic given SEED):
  1. Draw N_CANDIDATES random habitat->split assignments with numpy's
     default_rng(SEED).
  2. Drop candidates violating the constraints: each split needs
     >= MIN_FISH_HABITATS fish habitats, including at least one mangrove and
     one non-mangrove fish habitat.
  3. Score each remaining candidate by squared deviation from TARGET
     proportions, on total frames and on fish frames.
  4. Keep the lowest score (ties -> lowest candidate index).
The chosen assignment, seed, candidate index and score go to split_info.json.

Usage: python make_habitat_split.py <path/to/DeepFish/Segmentation> [out_dir]
"""
import sys, os, json, hashlib, numpy as np, pandas as pd

SEED = 20261105
N_CANDIDATES = 200_000
TARGET = {"train": 0.50, "val": 0.20, "test": 0.30}   # same as the official split (310/124/186)
SPLITS = list(TARGET)
MIN_FISH_HABITATS = {"train": 2, "val": 2, "test": 2}
# coarse habitat type (from SummeryOFdatset_190915.csv descriptions)
MANGROVE = {7117, 7393, 7398, 7585, 9852, 9866, 9870, 9894, 9898, 9908}

root = sys.argv[1]
out = sys.argv[2] if len(sys.argv) > 2 else os.path.dirname(os.path.abspath(__file__))
d = pd.read_csv(os.path.join(root, "segmentation.csv"))
d["fish"] = (d.labels == 1).astype(int)

hab = d.groupby("habitats").agg(n=("ID", "size"), fish=("fish", "sum")).sort_index()
H = hab.index.to_numpy(); n = hab.n.to_numpy(); f = hab.fish.to_numpy()
is_mg = np.array([h in MANGROVE for h in H])
tgt = np.array([TARGET[s] for s in SPLITS])

rng = np.random.default_rng(SEED)
best = None
for c in range(N_CANDIDATES):
    a = rng.integers(0, 3, size=len(H))            # 0=train 1=val 2=test
    ok = True
    for k, s in enumerate(SPLITS):
        if ((a == k) & (f > 0)).sum() < MIN_FISH_HABITATS[s]: ok = False; break
    if not ok: continue
    # every split must contain both a mangrove and a non-mangrove fish habitat
    for k in range(3):
        sf = (a == k) & (f > 0)
        if not (sf & is_mg).any() or not (sf & ~is_mg).any(): ok = False; break
    if not ok: continue
    pn = np.bincount(a, weights=n, minlength=3) / n.sum()
    pf = np.bincount(a, weights=f, minlength=3) / f.sum()
    score = float(((pn - tgt) ** 2).sum() + ((pf - tgt) ** 2).sum())
    if best is None or score < best[0]:
        best = (score, c, a.copy())

score, cand, a = best
assign = {int(h): SPLITS[k] for h, k in zip(H, a)}
d["split"] = d.habitats.map(assign)
cols = ["ID", "habitats", "labels", "classes", "frames"]
for s in SPLITS:
    d.loc[d.split == s, cols].to_csv(os.path.join(out, f"{s}.csv"), index=False)

summary = d.groupby("split").agg(frames=("ID", "size"), fish_frames=("fish", "sum"),
                                 habitats=("habitats", "nunique")).reindex(SPLITS)
summary["frac_frames"] = (summary.frames / len(d)).round(3)
summary["frac_fish"] = (summary.fish_frames / d.fish.sum()).round(3)
script_sha = hashlib.sha256(open(__file__, "rb").read()).hexdigest()
info = dict(seed=SEED, n_candidates=N_CANDIDATES, chosen_candidate=cand, score=score,
            target=TARGET, min_fish_habitats=MIN_FISH_HABITATS, script_sha256=script_sha,
            habitat_to_split=assign,
            per_habitat={int(h): dict(split=assign[int(h)], frames=int(nn), fish_frames=int(ff),
                                      mangrove=bool(m)) for h, nn, ff, m in zip(H, n, f, is_mg)},
            summary=summary.reset_index().to_dict(orient="records"))
json.dump(info, open(os.path.join(out, "split_info.json"), "w"), indent=2)

print(f"seed={SEED} candidate={cand} score={score:.5f}")
print(summary.to_string())
print(pd.DataFrame(info["per_habitat"]).T.sort_values(["split", "fish_frames"], ascending=[True, False]).to_string())
