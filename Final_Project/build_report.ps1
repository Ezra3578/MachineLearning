param([string]$Output = 'Final_Project/group3_final_project.pdf')

$ErrorActionPreference = 'Stop'
$destination = $ExecutionContext.SessionState.Path.GetUnresolvedProviderPathFromPSPath($Output)
$build = Join-Path $PSScriptRoot 'output/report-build'
$source = Join-Path $PSScriptRoot 'report'
New-Item -Path $build -ItemType Directory -Force | Out-Null

function Invoke-LaTeX {
    & pdflatex -interaction=batchmode -halt-on-error "-output-directory=$build" main.tex
    if ($LASTEXITCODE -ne 0) { throw "LaTeX failed. See $build/main.log" }
}

$oldBibInputs = $env:BIBINPUTS
Push-Location $source
try {
    Invoke-LaTeX
    Push-Location $build
    try {
        $separator = [IO.Path]::PathSeparator
        $env:BIBINPUTS = "$source$separator$oldBibInputs"
        & bibtex main
        if ($LASTEXITCODE -ne 0) { throw "BibTeX failed. See $build/main.blg" }
    } finally {
        $env:BIBINPUTS = $oldBibInputs
        Pop-Location
    }
    Invoke-LaTeX
    Invoke-LaTeX
    Copy-Item -LiteralPath "$build/main.pdf" -Destination $destination -Force
} finally {
    Pop-Location
}
