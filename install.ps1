<#
.SYNOPSIS
    Подготовка нового устройства: установка HumSpectra и настройка пути к msconvert.

.DESCRIPTION
    Скрипт ставит пакет в режиме разработки (pip install -e), затем ищет msconvert
    (PATH и стандартные каталоги ProteoWizard) и при необходимости сохраняет путь
    в профиль пользователя через `humspectra-ms doctor --set-msconvert`.

    Если msconvert не найден, можно передать каталог или zip-архив ProteoWizard:
    архив распакуется в %LOCALAPPDATA%\HumSpectra\tools и путь сохранится.

.PARAMETER Msconvert
    Полный путь к уже установленному msconvert.exe.

.PARAMETER PwizDir
    Каталог с распакованным ProteoWizard (msconvert.exe ищется рекурсивно).

.PARAMETER PwizZip
    Путь или URL zip-архива ProteoWizard. Будет распакован в профиль пользователя.

.PARAMETER Python
    Путь к python.exe, если автопоиск Python не подходит.

.PARAMETER SkipInstall
    Не выполнять pip install -e (пакет уже установлен).

.EXAMPLE
    powershell -ExecutionPolicy Bypass -File install.ps1

.EXAMPLE
    powershell -ExecutionPolicy Bypass -File install.ps1 -Msconvert "C:\Program Files\ProteoWizard\ProteoWizard 3.0.21229\msconvert.exe"

.EXAMPLE
    powershell -ExecutionPolicy Bypass -File install.ps1 -PwizZip .\pwiz-bin-windows-x86_64.zip
#>
[CmdletBinding()]
param(
    [string]$Msconvert,
    [string]$PwizDir,
    [string]$PwizZip,
    [string]$Python,
    [switch]$SkipInstall
)

$ErrorActionPreference = "Stop"
$root = $PSScriptRoot
$script:LastCode = 0

function Fail([string]$Message) {
    Write-Host "ОШИБКА: $Message" -ForegroundColor Red
    exit 2
}

function Invoke-Py {
    param([hashtable]$Py, [string[]]$Arguments)
    $pre = @($Py.Pre)
    & $Py.Exe @pre @Arguments
    $script:LastCode = $LASTEXITCODE
}

function Invoke-Doctor {
    param([hashtable]$Py, [string[]]$Extra, [switch]$Quiet)
    $pre = @($Py.Pre)
    $cliArgs = @("-m", "HumSpectra.mass_spectra.pipeline.cli", "doctor") + @($Extra)
    if ($Quiet) {
        & $Py.Exe @pre @cliArgs *> $null
    } else {
        & $Py.Exe @pre @cliArgs
    }
    $script:LastCode = $LASTEXITCODE
}

function Find-Msconvert {
    param([string]$Path)
    if (Test-Path -LiteralPath $Path -PathType Leaf) { return (Resolve-Path -LiteralPath $Path).Path }
    $found = Get-ChildItem -LiteralPath $Path -Filter "msconvert.exe" -Recurse -ErrorAction SilentlyContinue |
        Sort-Object FullName | Select-Object -First 1 -ExpandProperty FullName
    return $found
}

function Set-Msconvert {
    param([hashtable]$Py, [string]$Path)
    $exe = Find-Msconvert -Path $Path
    if (-not $exe) { Fail "msconvert.exe не найден: $Path" }
    Invoke-Doctor -Py $Py -Extra @("--set-msconvert", $exe)
    if ($script:LastCode -ne 0) { Fail "не удалось сохранить путь к msconvert: $exe" }
}

Write-Host "HumSpectra: подготовка окружения" -ForegroundColor Cyan

# --- Python 3.11+ -----------------------------------------------------------
$pyCandidates = @()
if ($Python) { $pyCandidates += @{ Exe = $Python; Pre = @() } }
$py = Get-Command "py.exe" -ErrorAction SilentlyContinue
if ($py) { $pyCandidates += @{ Exe = $py.Source; Pre = @("-3") } }
$py = Get-Command "python.exe" -ErrorAction SilentlyContinue
if ($py) { $pyCandidates += @{ Exe = $py.Source; Pre = @() } }

$pyChoice = $null
foreach ($candidate in $pyCandidates) {
    $pre = @($candidate.Pre)
    & $candidate.Exe @pre -c "import sys; raise SystemExit(0 if sys.version_info >= (3, 11) else 1)" 2>$null
    if ($LASTEXITCODE -eq 0) { $pyChoice = $candidate; break }
}
if (-not $pyChoice) {
    Fail "не найден Python 3.11+. Установите Python и повторите запуск (или укажите -Python)."
}
Write-Host ("Python: {0}" -f $pyChoice.Exe)

# Windows PowerShell 5.1 иначе декодирует кириллицу из вывода python-команд как ANSI.
$env:PYTHONIOENCODING = "utf-8"
try {
    [Console]::OutputEncoding = New-Object System.Text.UTF8Encoding($false)
    $OutputEncoding = [Console]::OutputEncoding
} catch { }

# --- пакет -----------------------------------------------------------------
if (-not $SkipInstall) {
    Invoke-Py -Py $pyChoice -Arguments @("-m", "pip", "--version")
    if ($script:LastCode -ne 0) {
        Invoke-Py -Py $pyChoice -Arguments @("-m", "ensurepip", "--upgrade")
    }
    Write-Host "pip install -e $root"
    Push-Location $root
    try {
        Invoke-Py -Py $pyChoice -Arguments @("-m", "pip", "install", "-e", $root)
    } finally {
        Pop-Location
    }
    if ($script:LastCode -ne 0) { Fail "pip install -e завершился с кодом $script:LastCode" }
}

# --- msconvert -------------------------------------------------------------
$configured = $false
if ($Msconvert) {
    Write-Host "Сохраняю путь к msconvert: $Msconvert"
    Set-Msconvert -Py $pyChoice -Path $Msconvert
    $configured = $true
} elseif ($PwizDir) {
    Write-Host "Ищу msconvert в $PwizDir"
    Set-Msconvert -Py $pyChoice -Path $PwizDir
    $configured = $true
}

if (-not $configured) {
    Invoke-Doctor -Py $pyChoice -Extra @() -Quiet:([bool]$PwizZip)
    if ($script:LastCode -eq 0) {
        Write-Host "Готово: msconvert найден и настроен." -ForegroundColor Green
        exit 0
    }
} else {
    Write-Host "Готово: msconvert найден и настроен." -ForegroundColor Green
    exit 0
}

# --- не нашли: распаковать архив, если он передан --------------------------
if ($PwizZip) {
    $package = $PwizZip
    if ($package -match "^https?://") {
        $downloads = Join-Path $env:LOCALAPPDATA "HumSpectra\downloads"
        New-Item -ItemType Directory -Force -Path $downloads | Out-Null
        $name = [IO.Path]::GetFileName(([uri]$package).AbsolutePath)
        if (-not $name) { $name = "proteowizard.zip" }
        $package = Join-Path $downloads $name
        Write-Host "Скачиваю $PwizZip ..."
        Invoke-WebRequest -Uri $PwizZip -OutFile $package -UseBasicParsing
    }
    if ($package -notmatch "\.zip$") {
        Fail "поддерживается только zip-архив. Распакуйте ProteoWizard вручную и передайте -PwizDir."
    }
    $tools = Join-Path $env:LOCALAPPDATA "HumSpectra\tools"
    New-Item -ItemType Directory -Force -Path $tools | Out-Null
    Write-Host "Распаковываю $package -> $tools"
    Expand-Archive -LiteralPath $package -DestinationPath $tools -Force
    $exe = Find-Msconvert -Path $tools
    if (-not $exe) { Fail "в архиве не найден msconvert.exe" }
    Set-Msconvert -Py $pyChoice -Path $exe
    Write-Host "Готово: msconvert распакован и настроен." -ForegroundColor Green
    exit 0
}

Write-Host ""
Write-Host "Установите ProteoWizard и повторите без переустановки пакета:"
Write-Host "  powershell -ExecutionPolicy Bypass -File install.ps1 -SkipInstall -Msconvert '<путь>\msconvert.exe'"
exit 1
