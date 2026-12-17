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
    [switch]$SkipInstaller,
    [switch]$RequireSearch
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

        # Install the package (without train/torch) + packaging tools.
        & $VenvPython -m pip install --no-build-isolation --no-deps -e .
        if ($LASTEXITCODE -ne 0) {
            # Fallback to normal editable install if build backend needs installing
            & $VenvPython -m pip install -e .
            if ($LASTEXITCODE -ne 0) { throw "pip install -e . failed" }
        }
        & $VenvPython -m pip install "gymnasium>=1.3.0" "openskill>=6.2" "numpy>=1.26" "pywebview>=5.3" "pyinstaller>=6.10"
        if ($LASTEXITCODE -ne 0) { throw "Failed to install packaging dependencies" }
    }

    $ManifestPath = Join-Path $RepoRoot "packaging\bundle\manifest.json"
    if (-not (Test-Path $ManifestPath)) {
        throw "Missing bundle manifest: $ManifestPath"
    }

    # Build native C99 search library (_fastmcts.dll) for Lv.7 (lv7)
    $MctsSrc = Join-Path $RepoRoot "src\seven523\_fastmcts.c"
    $MctsDll = Join-Path $RepoRoot "src\seven523\_fastmcts.dll"
    if (Test-Path $MctsSrc) {
        $Gcc = @(
            @(
                (Get-Command "gcc.exe" -ErrorAction SilentlyContinue | Select-Object -ExpandProperty Source),
                "$env:LOCALAPPDATA\Microsoft\WinGet\Links\gcc.exe",
                "C:\msys64\ucrt64\bin\gcc.exe",
                "C:\msys64\mingw64\bin\gcc.exe"
            ) | Where-Object { $_ -and (Test-Path $_) }
        )[0]
        $Clang = @(
            @(
                (Get-Command "clang.exe" -ErrorAction SilentlyContinue | Select-Object -ExpandProperty Source),
                "C:\Program Files\LLVM\bin\clang.exe"
            ) | Where-Object { $_ -and (Test-Path $_) }
        )[0]
        $Cl = Get-Command "cl.exe" -ErrorAction SilentlyContinue | Select-Object -ExpandProperty Source
        if ($Gcc) {
            Write-Host "[build] Compiling _fastmcts.dll via $Gcc ..."
            & $Gcc -O3 -shared -static-libgcc $MctsSrc -o $MctsDll
            if ($LASTEXITCODE -ne 0) { throw "gcc failed to build _fastmcts.dll" }
        } elseif ($Cl) {
            Write-Host "[build] Compiling _fastmcts.dll via $Cl ..."
            & $Cl /nologo /O2 /LD $MctsSrc "/Fe:$MctsDll"
            if ($LASTEXITCODE -ne 0) { throw "cl.exe failed to build _fastmcts.dll" }
            Remove-Item -ErrorAction SilentlyContinue (Join-Path $RepoRoot "_fastmcts.obj"), (Join-Path $RepoRoot "src\seven523\_fastmcts.lib"), (Join-Path $RepoRoot "src\seven523\_fastmcts.exp")
        } elseif ($Clang) {
            Write-Host "[build] Compiling _fastmcts.dll via $Clang ..."
            & $Clang -O3 -shared $MctsSrc -o $MctsDll
            if ($LASTEXITCODE -ne 0) { throw "clang failed to build _fastmcts.dll" }
        } elseif (Test-Path $MctsDll) {
            Write-Host "[build] Using existing pre-built $MctsDll" -ForegroundColor Yellow
        } elseif ($RequireSearch) {
            throw "No C compiler (gcc/cl/clang) found and -RequireSearch was set. Install MinGW-w64 (e.g. 'winget install BrechtSanders.WinLibs.POSIX.UCRT') and open a new terminal."
        } else {
            Write-Warning "No C compiler (gcc/cl/clang) found; _fastmcts.dll will be omitted and Lv.7 will not be included (install MinGW-w64 via 'winget install BrechtSanders.WinLibs.POSIX.UCRT' to include Lv.7)."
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
