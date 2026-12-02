<#
.SYNOPSIS
Builds the report PDF from the sibling LaTeX repository.

.DESCRIPTION
Without -All it builds the final report and writes it to -Output.
With -All it builds the final report and the four documents of the project:
  Final_Project/group3_final_project.pdf
  Final_Project/documents/group3_1_system_design.pdf
  Final_Project/documents/group3_2_experimental_results.pdf
  Final_Project/documents/group3_3_multiagent_analysis.pdf
  Final_Project/documents/group3_4_domain_integration.pdf
The documents go to a documents/ folder next to -Output. The build fails if a PDF is
outside its page range or has unresolved references (use -NoPageCheck to skip the ranges).
#>
param(
    [string]$Output = 'Final_Project/group3_final_project.pdf',
    [string]$Source,
    [switch]$All,
    [switch]$NoPageCheck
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
$options = @{ Output = $destination }
if ($All) { $options.All = $true }
if ($NoPageCheck) { $options.NoPageCheck = $true }
& $builder @options
