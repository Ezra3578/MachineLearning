param(
    [string]$Output = 'Final_Project/group3_final_project.pdf',
    [string]$Source
)

$ErrorActionPreference = 'Stop'
$destination = $ExecutionContext.SessionState.Path.GetUnresolvedProviderPathFromPSPath($Output)
if (-not $Source) {
    $workspace = Split-Path -Parent (Split-Path -Parent $PSScriptRoot)
    $Source = @('tex-team3-machine-learning', 'tex-team3-machine-learning-final-project') |
        ForEach-Object { Join-Path $workspace "$_/Final_Project" } |
        Where-Object { Test-Path -LiteralPath (Join-Path $_ 'main.tex') -PathType Leaf } |
        Select-Object -First 1
}
if (-not $Source) {
    throw 'No se encontro el articulo. Indica la carpeta Final_Project del repositorio LaTeX con -Source.'
}
$Source = (Resolve-Path -LiteralPath $Source).Path
$builder = Join-Path $Source 'build_report.ps1'
if (-not (Test-Path -LiteralPath $builder -PathType Leaf)) {
    throw "No se encontro el script de compilacion en $Source."
}
& $builder -Output $destination
