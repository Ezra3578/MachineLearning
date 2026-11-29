param(
    [string]$Python = 'python',
    [ValidateSet('saved', 'evaluate', 'full')]
    [string]$Stage = 'saved',
    [ValidateSet('auto', 'cuda', 'cpu')]
    [string]$Device = 'auto',
    [string]$Output = 'Final_Project/output/reproduction',
    [string]$DataRoot = 'Workshop_6/data'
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

$saved = 'Final_Project/results/runs'
$modelRoot = $saved
$runRoot = $saved
if ($Stage -ne 'saved') {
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
                foreach ($round in 1000, 3000, 6000) {
                    "$modelRoot/experiments/$group-$seed/checkpoint_$($round.ToString('D8')).pt"
                }
            }
            Invoke-Project 'evaluate' ($paths + @(
                '--split', $split, '--seed', 42, '--examples', 1024,
                '--out-dir', "$runRoot/fashion-$split-$seed", '--device', $Device
            ))
        }
    }
    foreach ($seed in $seeds) {
        $paths = foreach ($group in 'dqn-one', 'classical-one', 'corruption-one') {
            "$modelRoot/experiments/$group-$seed/checkpoint_00001000.pt"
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
