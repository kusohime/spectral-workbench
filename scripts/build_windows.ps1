$ErrorActionPreference = "Stop"

$ProjectRoot = (Resolve-Path (Join-Path $PSScriptRoot "..")).Path
Push-Location $ProjectRoot
try {
    uv sync --frozen --extra build
    uv run pyinstaller --noconfirm --clean SpectralWorkbench.spec
    Write-Host "Built: $ProjectRoot\dist\SpectralWorkbench\SpectralWorkbench.exe"
}
finally {
    Pop-Location
}

