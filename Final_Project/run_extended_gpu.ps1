$ErrorActionPreference = 'Stop'
Set-Location "C:\Users\santi\Documents\personal\ud\sem 10\ML\Git_ML\MachineLearning"
$python = '.\Workshop_2\.venv-rocm\Scripts\python.exe'
$saved  = 'Final_Project/results/runs'
$data   = 'Workshop_6/data'
$seeds  = 42, 43, 44
$IncludeE4 = $false          # cambia a $true para E4 (semillas 45 a 47)

function Run([string]$Module, [string[]]$Options) {
    & $python -m "Final_Project.src.$Module" @Options
    if ($LASTEXITCODE -ne 0) { throw "Falló: Final_Project.src.$Module $Options" }
}
function Ckpt([string]$Group, [int]$Seed, [int[]]$Rounds) {
    foreach ($r in $Rounds) { "$saved/experiments/$Group-$Seed/checkpoint_$($r.ToString('D8')).pt" }
}
# Ejecuta $Action solo si $Folder/$Marker no existe. Si la carpeta existe sin el marcador, la rehace.
function Step([string]$Folder, [string]$Marker, [scriptblock]$Action) {
    if (Test-Path -LiteralPath "$Folder/$Marker") { Write-Host "[omitido] $Folder"; return }
    if (Test-Path -LiteralPath $Folder) { Write-Host "[incompleto, se rehace] $Folder"; Remove-Item -LiteralPath $Folder -Recurse -Force }
    Write-Host "[inicio] $Folder  $(Get-Date -Format T)"
    & $Action
}

# E1: escalabilidad, 4 detectores
foreach ($seed in $seeds) {
    Step "$saved/experiments/dqn-four-$seed" 'summary.json' {
        Run 'train' @('--mode','dqn','--detectors',4,'--rounds',6000,'--checkpoint-every',1000,'--seed',$seed,
            '--out-dir',"$saved/experiments/dqn-four-$seed",'--device','cuda')
    }
}
# E1b: evaluación cruzada de E1
foreach ($split in 'val','test') {
    foreach ($seed in $seeds) {
        Step "$saved/fashion-$split-four-$seed" 'cross_play.json' {
            Run 'evaluate' ((Ckpt 'dqn-four' $seed 1000,3000,6000) + @('--split',$split,'--seed',42,'--examples',1024,
                '--out-dir',"$saved/fashion-$split-four-$seed",'--device','cuda'))
        }
    }
}
# E2 y E2b: juego médico con los generadores 43 y 44, y clasificadores
foreach ($gen in 43,44) {
    Step "$saved/pneumonia-$gen" 'summary.json' {
        Run 'train' @('--dataset','pneumonia','--mode','dqn','--rounds',3000,'--checkpoint-every',500,'--seed',$gen,
            '--data-root',$data,'--out-dir',"$saved/pneumonia-$gen",'--device','cuda')
    }
    foreach ($seed in $seeds) {
        Step "$saved/medical-gen$gen-$seed" 'test_scores.npz' {
            Run 'medical' @("$saved/pneumonia-$gen/checkpoint_00003000.pt",'--epochs',8,'--seed',$seed,
                '--data-root',$data,'--out-dir',"$saved/medical-gen$gen-$seed",'--device','cuda')
        }
    }
}
# E3: detector clásico normalizado
foreach ($seed in $seeds) {
    Step "$saved/experiments/classical-scaled-one-$seed" 'summary.json' {
        Run 'train' @('--mode','dqn','--detectors',1,'--detector','classical-scaled','--rounds',1000,'--checkpoint-every',1000,
            '--seed',$seed,'--out-dir',"$saved/experiments/classical-scaled-one-$seed",'--device','cuda')
    }
    $paths = foreach ($group in 'dqn-one','classical-one','classical-scaled-one') { Ckpt $group $seed 1000 }
    Step "$saved/ablation-extended-test-$seed" 'cross_play.json' {
        Run 'evaluate' ($paths + @('--split','test','--seed',42,'--examples',1024,
            '--out-dir',"$saved/ablation-extended-test-$seed",'--device','cuda'))
    }
}
# E4 (opcional): más semillas de dqn-two y fixed-two
if ($IncludeE4) {
    foreach ($seed in 45,46,47) {
        foreach ($c in @(@{ N = 'dqn-two'; M = 'dqn' }, @{ N = 'fixed-two'; M = 'fixed' })) {
            Step "$saved/experiments/$($c.N)-$seed" 'summary.json' {
                Run 'train' @('--mode',$c.M,'--detectors',2,'--rounds',6000,'--checkpoint-every',1000,'--seed',$seed,
                    '--out-dir',"$saved/experiments/$($c.N)-$seed",'--device','cuda')
            }
        }
    }
}
# Reagregación (analyze y report_tables escriben en una carpeta nueva y pueden repetirse)
Run 'analyze' @($saved, 'Final_Project/output/extended/figures')
Run 'report_tables' @('Final_Project/output/extended/figures/metrics.json', $saved, 'Final_Project/output/extended/tables')
Write-Host 'Listo.'


# Ejecutar:
# powershell -ExecutionPolicy Bypass -File "C:\Users\santi\Documents\personal\ud\sem 10\ML\Git_ML\MachineLearning\Final_Project\run_extended_gpu.ps1"
