# One-command install for Windows (PowerShell):
#   irm https://raw.githubusercontent.com/brusnyak/bp/main/install.ps1 -OutFile install.ps1; powershell -ExecutionPolicy Bypass -File install.ps1
# Safe to run again. Extra arguments go to `bp setup` (for example --langs de,sk,cs).
$ErrorActionPreference = "Stop"

$repo = if ($env:BP_REPO) { $env:BP_REPO } else { "https://github.com/brusnyak/bp.git" }
$bpHome = if ($env:BP_HOME) { $env:BP_HOME } else { Join-Path $HOME ".bp" }
$bin = if ($env:BP_BIN) { $env:BP_BIN } else { Join-Path $env:LOCALAPPDATA "Programs\bp" }

function Check($what) { if ($LASTEXITCODE) { Write-Host "$what failed."; exit 1 } }

foreach ($tool in "git", "python") {
    if (-not (Get-Command $tool -ErrorAction SilentlyContinue)) {
        Write-Host "Missing $tool. Install it (winget install Git.Git Python.Python.3.11), then run this again."; exit 1
    }
}

if (Test-Path (Join-Path $bpHome ".git")) {
    git -C $bpHome pull --ff-only; Check "git pull"
} elseif ((Test-Path $bpHome) -and (Get-ChildItem -Force $bpHome)) {
    Write-Host "$bpHome exists and is not a BP checkout. Set BP_HOME to another folder."; exit 1
} else {
    git clone $repo $bpHome; Check "git clone"
}

$cli = Join-Path $bpHome "scripts\bp_cli.py"
python $cli setup @args; Check "bp setup"

New-Item -ItemType Directory -Force $bin | Out-Null
Set-Content -Path (Join-Path $bin "bp.cmd") -Encoding ascii -Value "@echo off`r`npython `"$cli`" %*"
$userPath = [Environment]::GetEnvironmentVariable("Path", "User")
if (($userPath -split ";") -notcontains $bin) {
    [Environment]::SetEnvironmentVariable("Path", "$userPath;$bin", "User")
    Write-Host "Added $bin to your PATH. Open a new terminal to use 'bp'."
}

Write-Host "Installed. From any folder: bp (start), bp stop, bp update."
if ($env:BP_NO_START -ne "1") { python $cli start; Check "bp start" }
