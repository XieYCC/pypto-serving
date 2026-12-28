# Ships the pinned pypto-lib and the validation scripts to the dev env (CPU container) so that
# resume_cannlab.sh can send them to the Pod. No Pod call is made here.
#
# Usage (repository root on Windows):
#   powershell -NoProfile -ExecutionPolicy Bypass -File scripts\v41_visual\cannlab\ship_to_devenv.ps1 [-HostAlias <ssh alias>]
param([string]$HostAlias = "<dev-env-ssh-alias>")
$ErrorActionPreference = "Stop"
$repo = (Resolve-Path (Join-Path $PSScriptRoot "..\..\..")).Path
$tmp = Join-Path $env:TEMP "opencode\v41ship"
New-Item -ItemType Directory -Force -Path $tmp | Out-Null
Remove-Item "$tmp\pypto-lib.tar.gz", "$tmp\v41_visual.tgz" -ErrorAction SilentlyContinue
& tar -czf "$tmp\pypto-lib.tar.gz" --exclude=.git --exclude=__pycache__ --exclude=*.pyc -C $repo pypto-lib
if ($LASTEXITCODE -ne 0) { throw "tar pypto-lib failed" }
& tar -czf "$tmp\v41_visual.tgz" --exclude=__pycache__ -C $repo scripts/v41_visual
if ($LASTEXITCODE -ne 0) { throw "tar scripts failed" }
ssh -o BatchMode=yes $HostAlias "mkdir -p /mnt/workspace/v41-preval/ship"
if ($LASTEXITCODE -ne 0) { throw "ssh mkdir failed" }
scp -o BatchMode=yes "$tmp\pypto-lib.tar.gz" "$tmp\v41_visual.tgz" "${HostAlias}:/mnt/workspace/v41-preval/ship/"
if ($LASTEXITCODE -ne 0) { throw "scp failed" }
ssh -o BatchMode=yes $HostAlias "cd /mnt/workspace/v41-preval/ship && rm -rf cannlab scripts && mkdir -p cannlab && tar xzf v41_visual.tgz scripts/v41_visual/cannlab && mv scripts/v41_visual/cannlab/* cannlab/ && rm -rf scripts && cp cannlab/resume_cannlab.sh . && ls -la . cannlab"
Write-Output "shipped to /mnt/workspace/v41-preval/ship on the dev env; next: ssh $HostAlias 'bash /mnt/workspace/v41-preval/ship/resume_cannlab.sh <stage>'"
