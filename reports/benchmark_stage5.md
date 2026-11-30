# Stage 5: how well the good-parts-only models catch defects

Measured 2026-11-30 on one laptop GPU (RTX 4050, 6 GB). Every number here comes from the files in
`reports/benchmarks/`: one JSON per run, with every image score saved, so any figure can be
recomputed. `summary.md` there is the full table; `scripts/benchmark_suite.py` reruns it.

Data: VisA (CC BY 4.0), all 12 categories, and MVTec AD (CC BY-NC-SA 4.0, research use only),
all 15 categories. Neither dataset is in the repository or the product.

## How it was measured

The question a plant asks is: *if I train on good parts only and set the threshold so that about
1 in 100 good parts is rejected, what share of defective parts is caught?* That is the **catch
rate**, always given here with the **share of good test parts that were rejected**. A catch
rate alone means little: a low enough threshold catches everything.

To keep the result honest, it was decided before testing which data could steer decisions:

* **Development set** (6 VisA categories: pcb1, capsules, macaroni2, fryum, candle, pcb3).
  Ideas were tried and kept or dropped on these alone.
* **Held-out set** (the other 6 VisA categories and all 15 of MVTec AD). Run once, at the end,
  with the models and settings already fixed. Nothing was changed after seeing them.
* Within each category, the model is **chosen on validation data** (20% of the good training
  images plus artificial defects), never on the test set. The test set is only measured.

Three models were compared: **Dinomaly** (DINOv2-reg ViT-B, 3,000 training steps) and
**PatchCore** on two feature extractors (DINOv2-S and WideResNet-50).

## Result

| | categories | catch rate, model chosen on validation | good parts rejected | within the 1% target |
|---|---|---|---|---|
| Development (VisA) | 6 | mean 0.56, median 0.57 | 7 of 511 (1.4%) | 5 of 6 |
| **Held out, all** | **21** | **mean 0.85, median 0.95** | **19 of 918 (2.1%)** | **12 of 21** |
| Held out, VisA | 6 | mean 0.73 (0.31 to 0.95) | 3 of 451 (0.7%) | 5 of 6 |
| Held out, MVTec AD | 15 | mean 0.89 (0.18 to 1.00) | 16 of 467 (3.4%) | 7 of 15 |

Validation chose Dinomaly in 19 of the 21 held-out categories. Choosing the best model by
looking at the test set, which a plant cannot do, would give 0.89 instead of 0.85: validation
picks well except on screw (PatchCore 0.18, where Dinomaly caught 0.87).

Each model alone, on the 21 held-out categories:

| model | catch rate | good parts rejected | image AUROC | time per image |
|---|---|---|---|---|
| Dinomaly | 0.88 | 2.1% | 0.995 | 32 ms |
| PatchCore, DINOv2-S | 0.77 | 1.5% | 0.981 | 19 ms |
| PatchCore, WideResNet-50 | 0.79 | 2.5% | 0.977 | 18 ms |

The audit's earlier figure, "35 to 90%", came from 4 VisA categories. This is the first
measurement on all of VisA and MVTec AD with a protocol that cannot flatter itself.

## What changed in the product: leave-one-out calibration for PatchCore

The threshold used to come from a fifth of the good images, held back from training: with
~145 images and a 1% target, that is the single highest score, so one odd good image could
raise it above most defects (macaroni2: every model caught nothing).

PatchCore can now score each training image against its memory **without that image's own
patches**. The threshold then comes from every good image (about 720 on VisA), and all of
them also train the model. It is the default for PatchCore (`calibrate_on="auto"`); Dinomaly
cannot do it cheaply and keeps the held-back set.

Measured on the development set only, before the held-out run:

| PatchCore DINOv2-S | before | leave-one-out |
|---|---|---|
| mean catch rate | 0.39 | 0.45 |
| mean good parts rejected | 1.0% | 0.7% |
| worst category, good parts rejected | 3.0% | 1.0% |

It caught more in 5 of 6 categories and stayed within the 1% target in all 6; on pcb3 it
caught fewer (0.51 against 0.61) but came back within target (1% against 2%). For WideResNet-50 the result was mixed (more
caught, 2 of 6 categories over target), so DINOv2-S is the PatchCore of choice.

## Where the 1% promise did not hold, and why

Pooled over the held-out set, 2.1% of good parts were rejected, not 1%. Three causes, each
checked in the saved scores:

1. **The test images differ from the training images.** On MVTec carpet, leather, grid, wood
   and zipper, the typical good *test* image scores clearly higher than the typical good
   *training* image (Dinomaly's median: +31%, +33%, +21%, +23%, +13%; on wood every model
   shows it). The models still rank defects above good parts almost perfectly (AUROC 0.99 to
   1.00): the level moved, not the ranking. No threshold set on the training images can know about that. On a line, this is
   drift, and it is why the product watches the score distribution and recalibrates on an
   unbiased sample of the line's own parts (`model_registry` retraining) rather than trusting
   the factory-time threshold forever.
2. **Too few good images to calibrate.** Dinomaly holds back a fifth of the training images;
   on MVTec that is 10 to 63 images, too few to promise 1% (99 are needed), so
   the threshold falls back to the highest score plus 2%. Carpet: Dinomaly separated every
   defect from every good part, but its threshold rejected 4 of 28 good parts.
3. **Small test sets, and chance.** MVTec has 12 to 60 good test images per category, so one
   rejected part reads as 2% to 8%. On VisA (100 good test images), candle and pcb2 show no
   shift at all (median within 3%); their 2 or 3 rejects are single good images in the tail,
   and at a true 1% rate, 2 or more of 100 happens in about 1 run in 4. The pooled figure
   above counts parts, not percentages; 16 of its 19 rejected parts are on MVTec.

## Fewer good parts (C8)

PatchCore DINOv2-S with leave-one-out, trained on 10, 25, 50 or 100 randomly chosen good
images (each size its own random draw), development categories:

| category | 10 | 25 | 50 | 100 | all (~720) |
|---|---|---|---|---|---|
| candle | 0.95 (31%) | 0.76 (8%) | 0.57 (4%) | 0.42 (1%) | 0.56 (1%) |
| capsules | 0.16 (0%) | 0.20 (2%) | 0.27 (2%) | 0.19 (0%) | 0.42 (0%) |
| fryum | 0.82 (14%) | 0.70 (6%) | 0.51 (2%) | 0.51 (0%) | 0.57 (0%) |
| macaroni2 | 0.18 (9%) | 0.01 (3%) | 0.03 (2%) | 0.00 (1%) | 0.04 (1%) |
| pcb1 | 0.39 (5%) | 0.00 (0%) | 0.04 (0%) | 0.02 (0%) | 0.59 (1%) |
| pcb3 | 0.29 (0%) | 0.05 (0%) | 0.17 (0%) | 0.21 (0%) | 0.51 (1%) |

Cells: catch rate (good parts rejected).

* **With 10 to 25 good parts the system is not usable**: either many good parts are rejected
  (candle 31%, fryum 14%) or, where one good image happens to be unusual, almost nothing is
  caught. A high catch rate at 10 images is bought with false rejects; claiming it alone would
  mislead.
* **Below 99 images, 1% cannot be promised at all**, and up to about 100 the threshold is the
  single highest good score. pcb1's training images include a few unusual good ones (scoring
  1.8 to 3 times the next highest): each random draw of 25, 50 and 100 contained one, and caught 0 to 4%
  of defects. With all ~720, the threshold sits at the 99th percentile and they are outvoted.
* **About 100 good parts** brings false rejects within target on all 6 categories, at a catch
  rate below what the full set gives (0 to 0.51 against 0.04 to 0.59). Several hundred are needed for the full catch rate.

So competitors' "20 to 30 good parts" is not matched, and should not be claimed. A useful next
step is to flag a training image that looks unlike the others, so a person checks it before it
sets the threshold.

## Not tested

* **Tiles (2x2) with leave-one-out**: the patch memory for ~2,900 tiles needs about 9 GB of
  RAM at its peak, more than this 11.8 GB laptop can spare. A first attempt ran out of memory.
  Not measured; needs a larger machine.
* **Ensembles** of Dinomaly and PatchCore: not run, to keep the held-out run within a day.
* **MVTec AD 2 and MVTec LOCO**: not downloaded.
* Real parts from a real line: none. These are public datasets of other products.

## Early warning from machine data (C4)

A study on the simulator (`scripts/early_warning_study.py`, seeds 11, 23, 37, 125 defect
episodes, alarm level set so 5% of quiet cycles raise it): a defect was flagged one cycle ahead
in 33 episodes by the product's model, 53 by a model trained on "a defect within 10 cycles", and
68 by the simulator's own hidden defect probability (the ceiling). In the closed loop, where
repairs and setting changes keep moving the process, the 10-cycle model gave no gain and broke
its alarm budget, so the product does not use it. The share of quiet cycles flagged is now
reported (`quiet_cycles_flagged`), so a warning rate can be judged against its cost.
