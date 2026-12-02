<#
.SYNOPSIS
Rebuilds the figures, tables and metrics of the final project, and optionally trains and evaluates again.

.DESCRIPTION
Stages:
  saved     Rebuild figures, metrics.json and tables from the archived runs (no PyTorch run needed).
  evaluate  Repeat the offline evaluations with the archived checkpoints.
  full      Train every condition again in a new folder, evaluate and aggregate.
  extended  Train and evaluate the experiments added after the first release (4 detectors, the
            medical game with two more generators, the scaled classical detector and the
            Workshop 1 baseline) into Final_Project/results/runs, then aggregate. Output folders
            must not exist. Add -IncludeE4 to run seeds 45-47 of dqn-two and fixed-two as well.
            Add -Resume to skip the folders that are already complete, so the stage can run again
            on the archived tree. An incomplete folder stops the run: delete it first.
            The stage adds to the archived main runs in Final_Project/results/runs.
#>
param(
    [string]$Python = 'python',
    [ValidateSet('saved', 'evaluate', 'full', 'extended')]
    [string]$Stage = 'saved',
    [ValidateSet('auto', 'cuda', 'cpu')]
    [string]$Device = 'auto',
    [string]$Output = 'Final_Project/output/reproduction',
    [string]$DataRoot = 'Workshop_6/data',
    [switch]$IncludeE4,
    [switch]$Resume
)

$ErrorActionPreference = 'Stop'
$seeds = 42, 43, 44
$conditions = @(
    @{ Name = 'dqn-one'; Mode = 'dqn'; Detectors = 1; Rounds = 6000; Extra = @() },
    @{ Name = 'dqn-two'; Mode = 'dqn'; Detectors = 2; Rounds = 6000; Extra = @() },
    @{ Name = 'fixed-two'; Mode = 'fixed'; Detectors = 2; Rounds = 6000; Extra = @() },
    @{ Name = 'classical-one'; Mode = 'dqn'; Detectors = 1; Rounds = 1000; Extra = @('--detector', 'classical') },
    @{ Name = 'corruption-one'; Mode = 'dqn'; Detectors = 1; Rounds = 1000; Extra = @('--generator', 'corruption') }
)

function Invoke-Project([string]$Module, [string[]]$Options) {
    & $Python -m "Final_Project.src.$Module" @Options
    if ($LASTEXITCODE -ne 0) { throw "Failed: Final_Project.src.$Module $Options" }
}

# Like Invoke-Project for one output folder. With -Resume, a folder that holds its marker file is
# skipped and a folder without it stops the run. Without -Resume it behaves as Invoke-Project.
function Invoke-Step([string]$Folder, [string]$Marker, [string]$Module, [string[]]$Options) {
    if ($Resume) {
        if (Test-Path -LiteralPath "$Folder/$Marker") { Write-Host "[skipped] $Folder"; return }
        if (Test-Path -LiteralPath $Folder) { throw "Incomplete folder: $Folder. Delete it and run again." }
    }
    Invoke-Project $Module $Options
}

function Checkpoints([string]$Root, [string]$Group, [int]$Seed, [int[]]$Rounds) {
    foreach ($round in $Rounds) { "$Root/experiments/$Group-$Seed/checkpoint_$($round.ToString('D8')).pt" }
}

$saved = 'Final_Project/results/runs'
$modelRoot = $saved
$runRoot = $saved

if ($Stage -eq 'extended') {
    # E1: scalability, 1/2/4 detectors. E1b: offline evaluation of the 4-detector runs.
    foreach ($seed in $seeds) {
        Invoke-Step "$saved/experiments/dqn-four-$seed" 'summary.json' 'train' @(
            '--mode', 'dqn', '--detectors', 4, '--rounds', 6000, '--checkpoint-every', 1000, '--seed', $seed,
            '--out-dir', "$saved/experiments/dqn-four-$seed", '--device', $Device)
    }
    foreach ($split in 'val', 'test') {
        foreach ($seed in $seeds) {
            Invoke-Step "$saved/fashion-$split-four-$seed" 'cross_play.json' 'evaluate' ((Checkpoints $saved 'dqn-four' $seed 1000, 3000, 6000) + @(
                '--split', $split, '--seed', 42, '--examples', 1024,
                '--out-dir', "$saved/fashion-$split-four-$seed", '--device', $Device))
        }
    }
    # E2: medical game with two more generators. E2b: classifiers for each new generator.
    foreach ($generator in 43, 44) {
        Invoke-Step "$saved/pneumonia-$generator" 'summary.json' 'train' @(
            '--dataset', 'pneumonia', '--mode', 'dqn', '--rounds', 3000, '--checkpoint-every', 500,
            '--seed', $generator, '--data-root', $DataRoot, '--out-dir', "$saved/pneumonia-$generator",
            '--device', $Device)
        foreach ($seed in $seeds) {
            Invoke-Step "$saved/medical-gen$generator-$seed" 'test_scores.npz' 'medical' @(
                "$saved/pneumonia-$generator/checkpoint_00003000.pt", '--epochs', 8, '--seed', $seed,
                '--data-root', $DataRoot, '--out-dir', "$saved/medical-gen$generator-$seed", '--device', $Device)
        }
    }
    # E3: classical detector on standardized features, evaluated beside the original and the neural game.
    foreach ($seed in $seeds) {
        Invoke-Step "$saved/experiments/classical-scaled-one-$seed" 'summary.json' 'train' @(
            '--mode', 'dqn', '--detectors', 1, '--detector', 'classical-scaled', '--rounds', 1000,
            '--checkpoint-every', 1000, '--seed', $seed,
            '--out-dir', "$saved/experiments/classical-scaled-one-$seed", '--device', $Device)
        $paths = foreach ($group in 'dqn-one', 'classical-one', 'classical-scaled-one') {
            Checkpoints $saved $group $seed 1000
        }
        Invoke-Step "$saved/ablation-extended-test-$seed" 'cross_play.json' 'evaluate' ($paths + @(
            '--split', 'test', '--seed', 42, '--examples', 1024,
            '--out-dir', "$saved/ablation-extended-test-$seed", '--device', $Device))
    }
    # E4 (optional): more seeds of the learned and fixed two-detector games.
    if ($IncludeE4) {
        foreach ($seed in 45, 46, 47) {
            foreach ($condition in $conditions[1..2]) {
                Invoke-Step "$saved/experiments/$($condition.Name)-$seed" 'summary.json' 'train' @(
                    '--mode', $condition.Mode, '--detectors', $condition.Detectors, '--rounds', $condition.Rounds,
                    '--checkpoint-every', 1000, '--seed', $seed,
                    '--out-dir', "$saved/experiments/$($condition.Name)-$seed", '--device', $Device)
            }
        }
    }
    # Offline analysis of the nine main runs (CPU is enough). Folders that exist are kept.
    # Quality at every 1,000-round checkpoint, policy Q-values and robustness to noise and blur.
    foreach ($group in 'dqn-one', 'dqn-two', 'fixed-two') {
        foreach ($seed in $seeds) {
            $folder = "$saved/quality-time-$group-$seed"
            if (-not (Test-Path -LiteralPath $folder)) {
                Invoke-Project 'evaluate' ((Checkpoints $saved $group $seed 1000, 2000, 3000, 4000, 5000, 6000) + @(
                    '--split', 'test', '--seed', 42, '--examples', 1024, '--out-dir', $folder, '--device', $Device))
            }
        }
    }
    if (-not (Test-Path -LiteralPath "$saved/analysis/q_values.json")) { Invoke-Project 'offline_probes' @('q-values', $saved) }
    if (-not (Test-Path -LiteralPath "$saved/analysis/robustness.json")) {
        Invoke-Project 'offline_probes' @('robustness', $saved, '--device', $Device)
    }
    # Workshop 1 baseline: scikit-learn classifiers on CPU, for every saved generator.
    if (-not (Test-Path -LiteralPath "$saved/baseline-w1")) {
        $generators = foreach ($seed in $seeds) {
            foreach ($group in 'dqn-one', 'dqn-two', 'fixed-two') { Checkpoints $saved $group $seed 1000, 3000, 6000 }
        }
        Invoke-Project 'baseline_w1' ($generators + @('--warm-start', '--out-dir', "$saved/baseline-w1"))
    }
}
elseif ($Stage -ne 'saved') {
    if (Test-Path -LiteralPath $Output) { throw "Choose a new output folder: $Output" }
    $runRoot = $Output
    if ($Stage -eq 'evaluate') {
        New-Item -Path $runRoot -ItemType Directory | Out-Null
        Copy-Item -LiteralPath "$saved/experiments", "$saved/pneumonia" -Destination $runRoot -Recurse
        $modelRoot = $runRoot
    } else {
        $modelRoot = $runRoot
        foreach ($seed in $seeds) {
            foreach ($condition in $conditions) {
                $name = "$($condition.Name)-$seed"
                Invoke-Project 'train' (@(
                    '--mode', $condition.Mode, '--detectors', $condition.Detectors,
                    '--rounds', $condition.Rounds, '--checkpoint-every', 1000, '--seed', $seed,
                    '--out-dir', "$modelRoot/experiments/$name", '--device', $Device
                ) + $condition.Extra)
            }
        }
        Invoke-Project 'train' @(
            '--dataset', 'pneumonia', '--mode', 'dqn', '--rounds', 3000, '--checkpoint-every', 500,
            '--seed', 42, '--data-root', $DataRoot, '--out-dir', "$modelRoot/pneumonia", '--device', $Device
        )
    }
    foreach ($split in 'val', 'test') {
        foreach ($seed in $seeds) {
            $paths = foreach ($group in 'dqn-one', 'dqn-two', 'fixed-two') {
                Checkpoints $modelRoot $group $seed 1000, 3000, 6000
            }
            Invoke-Project 'evaluate' ($paths + @(
                '--split', $split, '--seed', 42, '--examples', 1024,
                '--out-dir', "$runRoot/fashion-$split-$seed", '--device', $Device
            ))
        }
    }
    foreach ($seed in $seeds) {
        $paths = foreach ($group in 'dqn-one', 'classical-one', 'corruption-one') {
            Checkpoints $modelRoot $group $seed 1000
        }
        Invoke-Project 'evaluate' ($paths + @(
            '--split', 'test', '--seed', 42, '--examples', 1024,
            '--out-dir', "$runRoot/ablation-test-$seed", '--device', $Device
        ))
        Invoke-Project 'medical' @(
            "$modelRoot/pneumonia/checkpoint_00003000.pt", '--epochs', 8, '--seed', $seed,
            '--data-root', $DataRoot, '--out-dir', "$runRoot/medical-$seed", '--device', $Device
        )
    }
}

Invoke-Project 'analyze' @($runRoot, "$Output/figures")
Invoke-Project 'report_tables' @("$Output/figures/metrics.json", $runRoot, "$Output/tables")
