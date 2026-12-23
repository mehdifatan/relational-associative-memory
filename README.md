# Relational associative memory

An adaptive-resonance (ART) memory that learns image features **without labels**. It stores *parts* of an image and *relations* between neighbouring parts.
Labels are used only in the final linear (ridge) read-out. The main components are compared with **unlearned controls of matched size**.

Paper: [`paper/relational_memory.pdf`](paper/relational_memory.pdf) · All experiments, including negative results: [`paper/supplement.pdf`](paper/supplement.pdf)

## Main results (CIFAR-10)

| Question | Gain over the control (points) | Seeds |
|---|---|---|
| Relational code vs random features of the same size | +1.94 ± 0.17 | 5/5 |
| Second module in series vs one module | +1.14 ± 0.20 | 3/3 |
| 16 image regions, each with its own prototypes, vs one shared set | +0.58 ± 0.09 | 3/3 |
| Plain ART vs random prototypes | −0.61 | 0/3 |
| ART + anti-Hebbian decorrelation vs random prototypes | +0.58 ± 0.32 | 5/5 |
| k-means on whitened pixels vs the unlearned patches it starts from (400 / 1600 / 4096 units) | +2.05 / +1.88 / +0.92 | 9/9 |

| Most accurate models (3 seeds) | Test accuracy |
|---|---|
| Regional ART + 1600 unlearned pixel patches | 79.05 ± 0.09 % |
| One layer of 4096 k-means prototypes on pixels (method of Coates, Ng and Lee, 2011) | 79.00 ± 0.46 % |
| Regional ART alone (Gabor input) | 75.15 ± 0.02 % |

A learning rate that falls with a prototype's age cut the drift seen by a frozen read-out from 3.1 to 0.1 points.

**Limits.** One data set. The depth test has one seed. Many variants were compared on the test set, so the best accuracies are slightly optimistic.

## Install

```bash
pip install -r requirements.txt
cd src
```

Run the scripts from `src/`, because they import each other. Most scripts download CIFAR-10 to `src/data`; the `relmem*` scripts use `src/cifar_np`.
A GPU is recommended. `deep_km_cpu.py` is written for CPU.

## Quick check

```bash
python som_net.py quick --input pixels --mode kmeans --layers 1 --units 400 --n-train 10000 --samples 50000
```

With all 50,000 training images and the default settings, 400 units reached 72.1 %.

## Reproduce

Paper sections in brackets. Repeat with `--seed 1`, `--seed 2`, … for the other seeds. In `relmem5.py`, `relmem6.py` and `join_km.py` the seed is a plain number.

| Result | Command |
|---|---|
| Parts and relations (4.1) | `python relmem2.py confirm` |
| Relational code vs random features; decorrelation, 300+600 prototypes (4.2) | `python gabor_items.py cifar10 --suite artdecor --seed 0` |
| The same at 600+1200 prototypes (4.1, 4.2) | `python gabor_items.py cifar10 --suite scale --seed 0` |
| One memory per frequency (4.1) | `python gabor_items.py cifar10 --suite streams --seed 0` |
| Two or three modules in series (4.1) | `python serial.py --seed 0 --modules 3` |
| Four stacked relational memories (4.5) | `python artstack.py --setting equal --seed 0` |
| Colour stream and lateral weights (4.1, 4.2) | `python lateral.py --seed 0` |
| Regional prototypes (4.1) | `python regional.py --seed 0` |
| Prototypes on pixels (4.3) | `python som_net.py km --input pixels --mode kmeans --layers 1 --units 1600 --proto learn --seed 0` (controls: `--proto patches`, `--proto gauss`) |
| Depth, and one wide layer (4.3) | `python deep_km_cpu.py deep`, `python deep_km_cpu.py deep_unlearned --proto patches`, `python deep_km_cpu.py wide --units 4096` |
| Regional ART joined with pixels (4.3) | `python join_km.py 0 feats` (computes the features it needs) |
| Drift and novelty gate (4.4) | `python relmem5.py switches 0`, `python relmem5.py gradual 0`; after all seeds: `python relmem5.py summary` |
| Monitor gate, module selection, target plasticity (4.4) | `python relmem6.py switches 0`; after all seeds: `python relmem6.py summary` |
| Parallel modules and hub (4.4) | `python relmem6.py static 0` |
| ART 3 (4.5) | `python art3.py --seed 0`, `python art3h.py --seed 0` |
| Topographic maps and RBF units (4.5) | `python topo.py --seed 0`, `python topox.py --seed 0` |
| Mushroom body (4.5) | `python gabor_items.py cifar10 --suite mbsweep --seed 0`, `--suite mbfew` |
| Figures 2–4 | `cd ../paper && python make_figures.py` |

## Contents

| Folder | Content |
|---|---|
| `src/` | Scripts; each starts with a description and its usage |
| `notebooks/` | The same experiments as self-contained Kaggle and Colab notebooks |
| `results/` | Numbers behind the paper's figures and main tables, as CSV |
| `paper/` | Paper, supplement and figure script |

The VisNet-style Hebbian networks and the BioPlasticNet comparison mentioned in the paper are not included here.

## Licence

MIT, see [`LICENSE`](LICENSE).
