# DeepFish (Segmentation) — Train/Test Leakage and Habitat-Level Split Correction

Applies to: the `deepfish` config of [TorbenGl/AQUABENCH](https://huggingface.co/datasets/TorbenGl/AQUABENCH)
(the DeepFish *Segmentation* subset, 620 images).

**Short answer:** the AQUABENCH `deepfish` config does **not** need to be rebuilt from scratch.
Each of its 620 rows was matched to its original DeepFish frame with a pixel difference of 0.00, so the
existing rows can be moved into the new habitat-level split as they are. Use
`rebuild_aquabench_deepfish.py` together with `aquabench_deepfish_mapping.csv`.

---

## 1. The problem: the official split shares clips across train, val and test

DeepFish images are frames taken from underwater videos (static cameras). The official
`train/val/test.csv` were made by shuffling **individual frames** and slicing them
(`df.sample(frac=1)` → `[:n]` in `DeepFish/modules/blobs_functions.py`). No grouping by video was used.

Segmentation subset (620 images; official split 310 / 124 / 186):

| | |
|---|---|
| Source clips | 57 (**27 with fish**, 30 empty "no fish") from 19 habitats |
| Clips with frames in >1 split | 50 / 57 (41 appear in all three) |
| Images from such shared clips | 98.4 % |
| Test frames with a train frame from the same clip | 185 / 186 |
| Frame sampling | every 10 video frames (~0.4 s) |
| Test frames whose nearest same-clip train frame is exactly 1 sampling step away | 71 % (95 % within 3 steps) |

(The Classification subset has the same issue: all 96 of its clips appear in train, val *and* test.)

Example test frames next to their nearest train frame (red = ground-truth mask):
`analysis/deepfish_seg_test_vs_train_pairs.jpg` shows the same fish in the same pose and position.

### How much it inflates the scores

A baseline that **learns nothing**: for each test image, copy the mask of the most similar train image
(pixel correlation on 64×36 thumbnails). Fish IoU is the AQUABENCH metric (foreground, background excluded).

| Split | Fish IoU | mIoU (bg+fish) |
|---|---|---|
| Official (frame-level) split | **0.439** | 0.713 |
| Same lookup, but only copying from *other clips* | 0.038 | 0.506 |
| Predict all background | 0.000 | 0.490 |
| **New habitat-level split (below)** | **0.000** | 0.475 |

On the official split, about 0.44 fish IoU can be reached by memorising neighbouring frames.

### Why split by habitat and not just by clip

The cameras are static, so different clips from the same habitat share the background.
Correlation of a test frame to its nearest train frame:

| Nearest train frame from… | Median correlation |
|---|---|
| the same clip | 0.997 |
| another clip, same habitat | 0.992 |
| a different habitat | 0.769 |

A clip-level split would still leave the scene/background shared between train and test. The
habitat is the unit that removes this. (AQUABENCH already splits SeaClear at dive level for the
same reason.)

---

## 2. The corrected split

Unit = **habitat**: every frame of a habitat (all clips, fish and empty) goes to exactly one split.

Procedure (`make_habitat_split.py`; random, but deterministic and recorded):

1. `numpy.random.default_rng(SEED=20261105)` draws 200,000 random habitat → split assignments.
2. Constraints: every split has ≥ 2 fish habitats, including at least one mangrove **and** one
   non-mangrove fish habitat.
3. Score = squared deviation from 50/20/30 (the official proportions), on total frames **and** fish frames.
4. The lowest score is chosen (ties → lowest candidate index). Chosen candidate: **#193080**.
5. Seed, candidate, score, script hash and the full habitat table are stored in `split_info.json`.

Changing `SEED` gives a different, equally traceable split.

| Split | Images | Fish images | Habitats (fish habitats in **bold**) |
|---|---|---|---|
| train | 302 (48.7 %) | 156 (50.3 %) | **9866, 7398, 7117, 9894, 9870, 9898, 9862**, 7393, 7463 |
| validation | 125 (20.2 %) | 60 (19.4 %) | **7623, 9892, 7585**, 7434 |
| test | 193 (31.1 %) | 94 (30.3 %) | **7482, 9908, 9852**, 7426, 7490, 9907 |

Verified: 0 habitats and 0 clips shared between splits; all 620 images are used exactly once; a re-run
gives byte-identical CSVs.

Habitat names (from `SummeryOFdatset_190915.csv`): 7482 low-complexity reef · 7623 reef trench ·
9892 bare substratum · 9862 large boulder · 7398 sandy mangrove prop roots · 7585 mixed-substratum
mangrove · 7117 rocky mangrove · 9866 muddy mangrove · 9870 muddy mangrove pneumatophores ·
9894 mangrove mixed pneumatophore · 9898 rocky mangrove boulder/trunk · 9908 large boulder +
pneumatophores · 9852 upper mangrove tall Rhizophora · 7393 upper mangrove medium Rhizophora ·
7426 complex reef · 7434 low algal bed · 7463 seagrass bed · 7490 boulders · 9907 rock shelf.
The mangrove / non-mangrove grouping is our own reading of these names (`MANGROVE` in the script).

### Caveats

- **Test is dominated by one habitat:** 7482 holds 61 of the 94 test fish images. Report per-habitat
  fish IoU next to the pooled number.
- **Train fish are mostly mangrove:** only 4 non-mangrove habitats have fish. Giving val and test
  one or two each leaves train with just 9862, so 145 of the 156 train fish images are mangrove.
- With 13 fish habitats, any single split is lumpy. For robust numbers, consider
  habitat-grouped k-fold cross-validation in addition to this split.
- Expect clearly lower scores than on the official split. That is the point: the new numbers
  measure generalisation to unseen scenes.

---

## 3. Applying it to AQUABENCH — no rebuild needed

The `deepfish` parquet files store only `image` and `mask` bytes (no filename/ID). Each row was
matched back to its original DeepFish frame by content (`analysis/match_aqb.py`):

| Check | Result |
|---|---|
| Rows matched | 620 / 620, all to **distinct** original frames |
| Pixel difference to match (0–255, 256×144 gray) | **0.00** for every row (next-best frame ≥ 0.78) |
| Mask agreement with original mask | 100 % of pixels for every row |
| AQUABENCH split vs official DeepFish split | identical for all 620 rows |

1920×1080 → 1024×576 is exactly 16:9, so the AQUABENCH preprocessing involved no crop, only a resize.
Images and masks therefore stay valid. **Only the split assignment changes.**

How rows move:

| current \ new | train | validation | test |
|---|---|---|---|
| train (310) | 150 | 61 | 99 |
| validation (124) | 65 | 16 | 43 |
| test (186) | 87 | 48 | 51 |

### Steps

```bash
pip install pyarrow pandas
```

```bash
hf download TorbenGl/AQUABENCH --repo-type dataset --include "deepfish/*" "_metadata/deepfish.json" --local-dir AQUABENCH
```

```bash
python rebuild_aquabench_deepfish.py AQUABENCH AQUABENCH_new
```

The script:
- reads the current `deepfish/{train,validation,test}/00000.parquet`,
- checks every row's image and mask sha256 against `aquabench_deepfish_mapping.csv` (it stops if anything differs),
- writes the rows **byte-for-byte unchanged** into the new splits (sorted by DeepFish ID, so the order is deterministic),
- keeps the Hugging Face `features` schema metadata,
- updates `_metadata/deepfish.json` (`splits` → 302 / 125 / 193, plus a `split_policy` note).

Tested locally: the output has 302 / 125 / 193 rows, every row is in its intended split, and the schema metadata is preserved.

Then copy `AQUABENCH_new/deepfish/` and `AQUABENCH_new/_metadata/deepfish.json` over the originals and push.

### Also update in the AQUABENCH README / paper

- Config table: `deepfish` 310 / 124 / 186 → **302 / 125 / 193**.
- Preprocessing §4 "Splits": DeepFish no longer uses the official split; it is re-split at the
  **habitat level** to avoid leakage between correlated frames (same reasoning as SeaClear's dive-level split).
- All DeepFish results need to be re-run; results on the old split are not comparable.
- Consider versioning (e.g. a tag/revision for the old split) so earlier numbers stay reproducible.

---

## 4. Files

| File | Purpose |
|---|---|
| `DEEPFISH_SPLIT_CORRECTION.md` | this document |
| `make_habitat_split.py` | builds the habitat split from the original DeepFish `Segmentation/segmentation.csv` |
| `split_info.json` | seed, chosen candidate, score, script hash, habitat → split table |
| `train.csv`, `val.csv`, `test.csv` | new split in the original DeepFish CSV format |
| `aquabench_deepfish_mapping.csv` | AQUABENCH row (split, index) → DeepFish ID, habitat, new split, match quality, sha256 |
| `rebuild_aquabench_deepfish.py` | re-partitions the AQUABENCH `deepfish` parquet files using the mapping |
| `analysis/seg_leak.py` | leakage analysis on the official split (lookup baseline, similarity) |
| `analysis/habitat.py` | same-habitat vs different-habitat similarity, example image pairs |
| `analysis/match_aqb.py` | matching AQUABENCH rows to original frames |
| `analysis/official_split_test_nearest_train.csv` | per test frame: nearest train frame and its similarity (official split) |
| `analysis/deepfish_seg_test_vs_train_pairs.jpg` | example test/train near-duplicate pairs |

Data source used: DeepFish from the Hugging Face mirror `Alzayats/DeepFish` (`DeepFish.tar`, identical
to the original release) and repo `alzayats/DeepFish`.
