# Runs the tiny-voca speech service directly with Python, no Docker.
$ErrorActionPreference = "Stop"
Set-Location -LiteralPath $PSScriptRoot

if (Test-Path -LiteralPath (Join-Path $PSScriptRoot ".env")) {
    Get-Content -LiteralPath (Join-Path $PSScriptRoot ".env") | ForEach-Object {
        if ($_ -match "^\s*([^#\s][^=]*)=(.*)$") {
            Set-Item -Path "env:$($matches[1].Trim())" -Value $matches[2].Trim()
        }
    }
}

$python = Join-Path $PSScriptRoot ".venv\Scripts\python.exe"
if (-not (Test-Path -LiteralPath $python)) {
    $python = "python"
}

$port = if ($env:TINY_VOCA_PORT) { $env:TINY_VOCA_PORT } else { "8882" }
& $python -m uvicorn proxy.main:app --host 0.0.0.0 --port $port
