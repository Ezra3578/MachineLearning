# Team 3 final project: multi-agent adversarial image generation and detection

Juan Andrés Jiménez Palomino. 
Jhojan Stiven Aragón Ramírez
Santiago Reyes Gómez
Course: Machine Learning
Supervisor: Carlos Andrés Sierra.
Universidad Distrital Francisco José de Caldas, 2026-III. 

The system learns to generate images, to tell them from real images and to prioritize a reconstruction audit. On Fashion-MNIST, nine 6,000-round runs with one or two detectors and Double DQN or fixed policies are compared, with extensions that use four detectors and six seeds. Generators and detectors from different stages are crossed. PneumoniaMNIST tests how distinguishable the generated radiographs are and what happens when they are added to the training data of a pneumonia classifier.

[Final report](group3_final_project.pdf) · [Aggregate results](results/figures/metrics.json) · [Figures](results/figures/) · [Runs and checkpoints](results/runs/) · [LaTeX repository of the report](https://github.com/Jhojan98/tex-team3-machine-learning) · Video (5 to 10 min): **pending, the link will be added here when it is published**

The four documents that make up the report are in [`documents/`](documents/): [1. System design](documents/group3_1_system_design.pdf), [2. Experimental results and analysis](documents/group3_2_experimental_results.pdf), [3. Multi-agent analysis](documents/group3_3_multiagent_analysis.pdf) and [4. Domain integration and validation](documents/group3_4_domain_integration.pdf). All five PDFs are built from the same LaTeX sections, so they agree. The LaTeX source and the instructions to build the PDFs are in the repository linked above.

## Results

- **Fashion-MNIST.** The balanced accuracy of the two DQN detectors rose from 50.6% to 61.5% between the first and the last 1,000 rounds. Late generators recovered part of the fooling rate against frozen detectors. The Fréchet distance rose from 2.065 for the initial W5 generator to 4.689 in the two-detector DQN condition. Audit precision also fell in that condition, from 32.4% to 27.5%.
- **Extensions.** With 1, 2 and 4 detectors, the late balanced accuracy falls from 72.5% to 61.5% and to 53.8%, and the Fréchet distance falls from 5.55 to 4.69 and to 3.92. With six seeds, DQN×2 and Fixed×2 cannot be told apart (a difference of +0.2 points, 95% interval from −2.1 to +2.5). With three medical generators, the mean AUC change from adding synthetic images is −0.0070 (−0.0132, −0.0051 and −0.0027 per generator). The details are in `results/figures/metrics.json` and in documents 2 to 4.
- **PneumoniaMNIST.** The independent detector reached a ROC-AUC of 1.000 (rounded). With the same training budget, the classifier AUC was 0.9757 with real data, 0.9625 when synthetic images were added and 0.9698 when real resamples with the same class proportions were added. These figures are for the first medical generator. The controls of the first generator were evaluated with a different PyTorch build than those of the other two (see "Repeat the evaluation or the training").

## Repository layout

| Path | Content |
|---|---|
| `src/agents/`, `src/environment/` | The agents (generator, detector, evaluator, Double DQN policies) and the environment (the round of the game). |
| `src/train.py`, `src/evaluate.py` | The training loop and the offline evaluation. The other modules are listed in "Code by module". |
| `tests/` | Automatic tests (pytest, CPU). |
| `results/runs/` | Logs, checkpoints and offline evaluations of every run. |
| `results/figures/` | Figures and `metrics.json`, rebuilt from the runs. |
| `group3_final_project.pdf`, `documents/` | The final report and its four documents. |
| `reproduce.ps1` | Rebuilds the results from saved runs, evaluates again or trains again. |
| `requirements.txt`, `requirements-dev.txt`, `requirements-rocm-freeze.txt` | Dependencies to rebuild the results, to run the tests and the exact ROCm environment of the team. |

## Reproduce tables and figures from the saved runs

Run from the root of the repository (`MachineLearning`) in PowerShell. This step uses Python 3.11 and the versioned files. It does not need PyTorch, a GPU or a data download.

```powershell
python -m venv .venv
$python = '.\.venv\Scripts\python.exe'
& $python -m pip install -r Final_Project/requirements.txt
& .\Final_Project\reproduce.ps1 -Python $python -Stage saved -Output Final_Project/output/rebuild
```

The command writes figures, metrics and LaTeX tables to `output/rebuild`. The source of the report is in the LaTeX repository (branch `codex/final-project-report`), which also holds the bibliography, the tables and the figures used by the PDFs. Its README explains how to build them.

To check where the figures come from, `results/runs/experiments` holds the logs and checkpoints of the nine main runs and six ablations, and those of the extensions (four detectors, the standardized classical detector, seeds 45 to 47 and medical generators 43 and 44). The folders `fashion-val-*`, `fashion-test-*` and `ablation-test-*` hold the results of the crosses between generators and detectors. `pneumonia` holds the medical game, and `medical-*` keeps the results, weights and real test scores of each evaluation. The training checkpoints include the policies with their target networks, the optimizers and the random states. Only the checkpoints that some result uses are kept: the nine main runs keep their six checkpoints (rounds 1,000 to 6,000), the four-detector runs keep rounds 1,000, 3,000 and 6,000, the medical games keep round 3,000, the ablations keep round 1,000, and seeds 45 to 47 keep only their logs and summaries. Resuming or evaluating one of those runs from a deleted checkpoint requires training it again.

## Repeat the evaluation or the training

Install a compatible pair of PyTorch and torchvision for your machine. `--device auto` picks CUDA or ROCm when PyTorch finds the accelerator, and uses the CPU otherwise. For a CPU environment, add PyTorch to the environment of the previous section:

```powershell
& $python -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
```

The runs of the report used Windows, a Radeon RX 6600 (`gfx1032`), Python 3.11.9, NumPy 2.2.6, scikit-learn 1.9.1 and Matplotlib 3.11.2, with two builds of PyTorch:

- PyTorch `2.16.0a0+rocm10.3.0a20261116` and torchvision `0.30.0a0+rocm10.3.0a20261116` for the first delivery: the nine main runs, the one-opponent controls and the first medical generator.
- PyTorch `2.15.0+rocm10.3.0a20261201` and torchvision `0.29.2+rocm10.3.0a20261201` for the extensions: four detectors, the standardized classical detector, seeds 45 to 47 and medical generators 43 and 44. This is the environment of [`requirements-rocm-freeze.txt`](requirements-rocm-freeze.txt). The build of every run is recorded in its `summary.json`.

With the ROCm environment of the team, `$python = '.\Workshop_2\.venv-rocm\Scripts\python.exe'` can be used. The [TheRock guide](https://github.com/ROCm/TheRock/blob/main/RELEASES.md#installing-pytorch) describes the installation on a compatible machine, and its [GPU matrix](https://github.com/ROCm/TheRock/blob/main/SUPPORTED_GPUS.md#amd-radeon---windows) lists the support for `gfx1032`. Nightly builds can rotate. Changing the backend can change sampling, numerical results and timings.

Fashion-MNIST is read from the W1 IDX files with the stratified 70/15/15 indices of W2 (`Workshop_2/data/splits.json`). The reference weights of W2, W4 and W5 are versioned. For the medical domain, download the 28 × 28 file to the expected folder and check its hash. Another folder can be given with `-DataRoot`. [Official distribution on Zenodo](https://zenodo.org/records/10519652)

```powershell
New-Item -ItemType Directory -Force Workshop_6/data | Out-Null
$medicalData = 'Workshop_6/data/pneumoniamnist.npz'
if (-not (Test-Path $medicalData)) {
    Invoke-WebRequest 'https://zenodo.org/records/10519652/files/pneumoniamnist.npz?download=1' -OutFile $medicalData
}
if ((Get-FileHash $medicalData -Algorithm MD5).Hash -ne '28209EDA62FECD6E6A2D98B1501BB15F') {
    throw 'The hash of the PneumoniaMNIST file does not match.'
}
```

Repeat the evaluations with the saved models, or generate all the runs in new folders:

```powershell
& .\Final_Project\reproduce.ps1 -Python $python -Stage evaluate -Output Final_Project/output/reeval
& .\Final_Project\reproduce.ps1 -Python $python -Stage full -Output Final_Project/output/full
```

`evaluate` repeats the Fashion-MNIST crosses for batches of 1,024 real images, trains the medical classifiers of each seed and computes AUC differences with a paired bootstrap. `full` also trains the three main conditions and two ablations with seeds 42, 43 and 44, and the medical game with seed 42. Use `-Device cpu` for short checks when there is no GPU.

## Hyperparameters and seeds

The full table is in the report (chapter 8, "Double DQN and round order"). The main values are:

| Item | Value |
|---|---|
| Seeds | 42, 43 and 44 (45 to 47 in the six-seed comparison); split seed 42 |
| Rounds | 6,000 for the main runs and the four-detector runs (checkpoint every 1,000), 1,000 for the controls, 3,000 for the medical game (checkpoint every 500) |
| Batches | 32 training and 32 probe images per round; 32/m real and 32/m synthetic images per detector with m detectors |
| Image models | Adam, learning rate 2e-4, betas (0.5, 0.999) |
| Policies | MLP 7 → 32 → 2 with ReLU, Adam at 1e-3, discount 0.90, replay buffer of 2,048, batches of 8, target copy every 20 updates, smooth L1 loss, gradient norm clipped to 5 |
| Exploration | epsilon = max(0.10, 0.995^(t−1)) |

## Reproduction times

CPU times were measured on a laptop with 4 CPU threads (no GPU): about 0.5 s per round with 1, 2 or 4 detectors, so a 6,000-round run takes about 50 min; the other CPU times for single runs are estimated from that rate. GPU times are the training times recorded in the logs of the Radeon RX 6600 (`rounds.jsonl`, summed over the rounds). They do not include the offline evaluations, which were not timed on the GPU.

| What | CPU | GPU (RX 6600) |
|---|---|---|
| A 6,000-round main run | about 50 min | 4.7 min with 1 detector (47 ms per round), 5.4 min with 2 (55 ms), 6.7 min with 4 (67 ms) |
| A 3,000-round medical game | about 25 min (estimated) | 2.8 min (55 ms per round) |
| A 1,000-round control run | about 8 min (estimated) | 0.5 to 0.7 min |
| `-Stage saved` (figures, `metrics.json` and tables from the saved runs) | 30 s to 1 min | the same, no GPU is used |
| `pytest Final_Project` / `-m slow` | 30 s / 1 min | the same, tests run on the CPU |
| Quality per checkpoint (9 runs), Q-values, robustness and W1 baseline | 9 + 0.2 + 1 + 4 min | not timed |
| `-Stage evaluate` | tens of minutes | not timed |
| `-Stage full` (63,000 rounds) | about 9 h | about 50 min of training, plus evaluations |
| `-Stage extended` (E1 to E3, 27,000 rounds, plus evaluations) | about 4 h | about 27 min of training, plus evaluations |
| `-IncludeE4` (36,000 more rounds) | not timed | about 30 min of training |

The exact versions of the ROCm environment are in [`requirements-rocm-freeze.txt`](requirements-rocm-freeze.txt).

## Integration test and resuming

```powershell
& $python -m Final_Project.src.train --device cpu --mode dqn --rounds 12 --checkpoint-every 12 --out-dir Final_Project/output/pilot-repro
& $python -m Final_Project.src.train --device cpu --mode dqn --rounds 24 --resume Final_Project/output/pilot-repro/checkpoint_00000012.pt
```

`--rounds` is the cumulative total when resuming. Use the last checkpoint of the run and the same backend. With the same seed, the resumed run writes the same log as an uninterrupted 24-round run (`pytest` checks it). The old `smoke` mode and `environment/fashion.py` were removed: the integration flow uses the same `Game` as the training. Training runs hold out 10% of the training split for rewards. The official validation and test partitions never take part in the game updates.

## Automatic tests

```powershell
& $python -m pip install -r Final_Project/requirements-dev.txt
& $python -m pytest Final_Project            # fast, on the CPU (under one minute)
& $python -m pytest Final_Project -m slow    # rebuilds every saved aggregate and compares the hash of metrics.json
```

The tests check the masking of illegal actions in Double DQN, `roc` and `frechet` against known values, a short game of every condition (1, 2 and 4 detectors, classical, standardized classical, no GAN and fixed schedule), the round trip of a checkpoint and of `rounds.jsonl`, resuming from round 12 to 24, the cross with four detectors, the W1 baseline, and the equilibria of games with a known solution. They need the Fashion-MNIST data of W1 and W2 and the checkpoints of W2 and W5; without them those tests are skipped.

## Code by module

| Module | Content |
|---|---|
| `src/agents/roles.py` | The three agents (generator, detector, evaluator) with `perceive`, `act` and `learn`. |
| `src/agents/models.py` | Detectors (SmallCNN, the strided detector of W5, MLP, residual, and logistic with or without standardization), the generator and the autoencoder. |
| `src/agents/policy.py` | Double DQN with a replay buffer. |
| `src/environment/learning.py` | `Game`: the order of the round, the random streams and the checkpoints. |
| `src/train.py`, `src/learning_run.py` | Command line, training and resuming (`--detectors 1\|2\|4`, `--detector neural\|classical\|classical-scaled`). |
| `src/evaluate.py`, `src/medical.py` | Offline evaluation on Fashion-MNIST and the medical experiment. |
| `src/baseline_w1.py` | The W1 baseline with scikit-learn (logistic regression, random forest and boosting) on 7 image features and on pixels with PCA. |
| `src/offline_probes.py`, `src/game_analysis.py` | Q-values and robustness of the saved checkpoints; the empirical game (Nash, exploitability, Pareto), quality over time and the dynamics of the medical game. |
| `src/analyze.py`, `src/report_tables.py` | Aggregates, figures, `metrics.json` and LaTeX tables. |
| `src/plots.py` | Debugging plots that the report does not use. |

## Added experiments (stage `extended`)

`reproduce.ps1 -Stage extended` trains and evaluates experiments E1 to E3 (E1: four detectors; E2: the medical game with seeds 43 and 44; E3: the standardized classical detector) and, with `-IncludeE4`, seeds 45 to 47 of `dqn-two` and `fixed-two`. It writes to `results/runs` and rejects folders that already exist. It adds experiments on top of the archived main runs, which must be in `results/runs`. With `-Resume` it skips the folders that are complete, so it can run on the current tree without training anything again; an incomplete folder stops the run and must be deleted first. It also runs, on the CPU, the W1 baseline, the quality of each checkpoint, the Q-values and the robustness. Then it aggregates again: `analyze` adds `scaling`, `six_seeds`, `medical_generators`, `ablations_extended`, `game_analysis` and `baseline_w1` to `metrics.json` only when their runs exist.

```powershell
& .\Final_Project\reproduce.ps1 -Python $python -Stage extended -Output Final_Project/output/extended
```

The report describes the rewards, the hyperparameters and the order of the updates in its methodology chapter.
