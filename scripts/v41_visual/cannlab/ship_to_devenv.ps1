# Ships the pinned pypto-lib and the validation scripts to the dev env (CPU container) so that
# resume_cannlab.sh can send them to the Pod. No Pod call is made here.
#
# Usage (repository root on Windows):
#   powershell -NoProfile -ExecutionPolicy Bypass -File scripts\v41_visual\cannlab\ship_to_devenv.ps1 -HostAlias <ssh alias> -WorkspaceRoot <workspace-root>
param(
    [Parameter(Mandatory)][ValidatePattern('^[A-Za-z0-9_][A-Za-z0-9_.@-]*$')][string]$HostAlias,
    [Parameter(Mandatory)][ValidatePattern('^/[a-zA-Z0-9._/-]+\z')][string]$WorkspaceRoot
)
$ship = "$WorkspaceRoot/v41-preval/ship"
$ErrorActionPreference = "Stop"
$repo = (Resolve-Path (Join-Path $PSScriptRoot "..\..\..")).Path
$tmp = Join-Path $env:TEMP "opencode\v41ship"
New-Item -ItemType Directory -Force -Path $tmp | Out-Null
Remove-Item "$tmp\pypto-lib.tar.gz", "$tmp\v41_visual.tgz" -ErrorAction SilentlyContinue
& tar -czf "$tmp\pypto-lib.tar.gz" --exclude=.git --exclude=__pycache__ --exclude=*.pyc -C $repo pypto-lib
if ($LASTEXITCODE -ne 0) { throw "tar pypto-lib failed" }
& tar -czf "$tmp\v41_visual.tgz" --exclude=__pycache__ -C $repo scripts/v41_visual
if ($LASTEXITCODE -ne 0) { throw "tar scripts failed" }
ssh -o BatchMode=yes $HostAlias "mkdir -p $ship"
if ($LASTEXITCODE -ne 0) { throw "ssh mkdir failed" }
scp -o BatchMode=yes "$tmp\pypto-lib.tar.gz" "$tmp\v41_visual.tgz" "${HostAlias}:$ship/"
if ($LASTEXITCODE -ne 0) { throw "scp failed" }
ssh -o BatchMode=yes $HostAlias "cd $ship && mkdir -p cannlab && tar xzf v41_visual.tgz --strip-components=3 -C cannlab scripts/v41_visual/cannlab && cp cannlab/resume_cannlab.sh ."
if ($LASTEXITCODE -ne 0) { throw "remote extraction failed" }
Write-Output "Shipped to $ship. Set DEVENV_API_BASE and V41_WORKSPACE on the dev env before running resume_cannlab.sh."
