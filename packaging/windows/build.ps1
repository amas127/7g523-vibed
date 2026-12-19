<#
.SYNOPSIS
    Build the standalone Windows executable and Inno Setup installer for 7鬼523.

.DESCRIPTION
    1. Creates an isolated torch-free packaging venv (.venv-pack) using Python 3.12.
    2. Installs 7g523 plus lightweight runtime/build deps (numpy, pywebview, pyinstaller).
    3. Runs PyInstaller using packaging/7g523.spec -> dist/7g523/7g523.exe.
    4. Runs an automated headless smoke test against dist/7g523/7g523.exe.
    5. Compiles dist/installer/7g523-Setup-<Version>.exe with Inno Setup 6 (iscc.exe).

.EXAMPLE
    .\packaging\windows\build.ps1
    .\packaging\windows\build.ps1 -Version 0.2.0 -SkipInstaller
#>
[CmdletBinding()]
param(
    [string]$Version = "",
    [string]$Python = "python",
    [switch]$SkipVenvInstall,
    [switch]$SkipInstaller
)

$ErrorActionPreference = "Stop"

$RepoRoot = (Resolve-Path (Join-Path $PSScriptRoot "..\..")).Path
Push-Location $RepoRoot

try {
    if (-not $Version) {
        $PyProject = Get-Content (Join-Path $RepoRoot "pyproject.toml") -Raw
        if ($PyProject -match '(?m)^version\s*=\s*"([^"]+)"') {
            $Version = $Matches[1]
        } else {
            $Version = "0.1.0"
        }
    }
    Write-Host "[build] 7g523 Windows installer build (version $Version)" -ForegroundColor Cyan

    $VenvDir = Join-Path $RepoRoot ".venv-pack"
    $VenvPython = Join-Path $VenvDir "Scripts\python.exe"

    if (-not (Test-Path $VenvPython)) {
        Write-Host "[build] Creating clean packaging venv at $VenvDir ..."
        & $Python -m venv $VenvDir
        if ($LASTEXITCODE -ne 0) { throw "Failed to create venv with '$Python'" }
    }

    if (-not $SkipVenvInstall) {
        Write-Host "[build] Installing torch-free runtime + packaging dependencies ..."
        & $VenvPython -m pip install --upgrade pip
        if ($LASTEXITCODE -ne 0) { throw "pip upgrade failed" }

        # Install the package (without train/torch/scipy) + packaging tools.
        & $VenvPython -m pip install --no-deps -e .
        if ($LASTEXITCODE -ne 0) { throw "pip install --no-deps -e . failed" }
        & $VenvPython -m pip install "gymnasium>=1.3.0" "openskill>=6.2" "numpy>=1.26" "pywebview>=5.3" "pyinstaller>=6.10"
        if ($LASTEXITCODE -ne 0) { throw "Failed to install packaging dependencies" }
    }

    $BundleDir = Join-Path $RepoRoot "packaging\bundle"
    $ManifestPath = Join-Path $BundleDir "manifest.json"
    if (-not (Test-Path $ManifestPath)) {
        throw "Missing bundle manifest: $ManifestPath"
    }

    # Verify every ckpt: model referenced in manifest.json exists before bundling.
    $ManifestDoc = Get-Content $ManifestPath -Raw -Encoding UTF8 | ConvertFrom-Json
    foreach ($Subj in $ManifestDoc.subjects) {
        $Spec = [string]$Subj.spec
        if ($Spec.StartsWith("ckpt:")) {
            $RelPath = $Spec.Substring(5).Trim() -replace '/', '\'
            $ModelFile = Join-Path $BundleDir $RelPath
            if (-not (Test-Path $ModelFile)) {
                throw "Missing bundled model for '$($Subj.id)': $ModelFile"
            }
        }
    }

    Write-Host "[build] Running PyInstaller (packaging/7g523.spec) ..."
    & $VenvPython -m PyInstaller --clean --noconfirm (Join-Path $RepoRoot "packaging\7g523.spec")
    if ($LASTEXITCODE -ne 0) { throw "PyInstaller failed" }

    $BuiltExe = Join-Path $RepoRoot "dist\7g523\7g523.exe"
    if (-not (Test-Path $BuiltExe)) {
        throw "Expected executable not found: $BuiltExe"
    }

    Write-Host "[build] Running headless smoke test on $BuiltExe ..."
    $SmokeDataDir = Join-Path $env:TEMP ("7g523-smoke-" + [guid]::NewGuid().ToString("N"))
    $SmokeProc = Start-Process -FilePath $BuiltExe -ArgumentList @("--smoke-test", "--data-dir", $SmokeDataDir) -Wait -PassThru
    $SmokeCode = $SmokeProc.ExitCode
    if (Test-Path (Join-Path $SmokeDataDir "desktop.log")) {
        Get-Content (Join-Path $SmokeDataDir "desktop.log") | ForEach-Object { Write-Host "  $_" }
    }
    if (Test-Path $SmokeDataDir) { Remove-Item -Recurse -Force $SmokeDataDir }
    if ($SmokeCode -ne 0) { throw "Smoke test failed with exit code $SmokeCode" }

    if ($SkipInstaller) {
        Write-Host "[build] Done (installer skipped). App directory: dist\7g523" -ForegroundColor Green
        return
    }

    $IsccCandidates = @(
        @(
            (Get-Command "iscc.exe" -ErrorAction SilentlyContinue | Select-Object -ExpandProperty Source),
            "${env:ProgramFiles(x86)}\Inno Setup 6\ISCC.exe",
            "$env:ProgramFiles\Inno Setup 6\ISCC.exe",
            "$env:LOCALAPPDATA\Programs\Inno Setup 6\ISCC.exe"
        ) | Where-Object { $_ -and (Test-Path $_) }
    )

    if (-not $IsccCandidates) {
        Write-Warning "Inno Setup 6 (ISCC.exe) not found. Install it from https://jrsoftware.org/isdl.php and re-run, or run with -SkipInstaller."
        Write-Host "[build] Standalone folder is ready at: dist\7g523" -ForegroundColor Yellow
        return
    }

    $Iscc = $IsccCandidates[0]
    Write-Host "[build] Compiling Setup installer via $Iscc ..."
    & $Iscc "/DAppVersion=$Version" (Join-Path $RepoRoot "packaging\windows\installer.iss")
    if ($LASTEXITCODE -ne 0) { throw "Inno Setup compilation failed" }

    $SetupExe = Join-Path $RepoRoot "dist\installer\7g523-Setup-$Version.exe"
    if (Test-Path $SetupExe) {
        $SizeMB = [math]::Round((Get-Item $SetupExe).Length / 1MB, 2)
        Write-Host "[build] SUCCESS: $SetupExe ($SizeMB MB)" -ForegroundColor Green
    } else {
        Write-Host "[build] Installer built under dist\installer\" -ForegroundColor Green
    }
}
finally {
    Pop-Location
}
