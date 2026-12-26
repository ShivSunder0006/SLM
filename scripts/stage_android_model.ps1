<#
.SYNOPSIS
    Stage the model and game pool into the Android app and pin their SHA-256 in gradle.properties.

.DESCRIPTION
    Phase 10 step (roadmap "model-staging script"). It:
      1. checks the GGUF's SHA-256 against benchmarks/results/quant_files.json (Phase 9) for the
         chosen format, and the pool's against benchmarks/steering/game_pool_meta.json (ADR-023);
      2. copies both into android/app/src/main/assets/ (skipped when the copy is already identical);
      3. writes edgelm.modelFile, edgelm.modelSha256 and edgelm.poolSha256 into
         android/gradle.properties (LF, no BOM; other lines kept);
      4. writes android/local.properties with sdk.dir if it does not exist yet.
    The app checks both hashes at runtime (ModelInstaller, AppViewModel), so a stale asset fails
    loudly on the phone as well. A hash mismatch here stops the script and changes nothing.

.EXAMPLE
    powershell -ExecutionPolicy Bypass -File scripts\stage_android_model.ps1
.EXAMPLE
    powershell -File scripts\stage_android_model.ps1 -Model D:\gguf\edgelm-100m-q8_0.gguf -Check
#>
[CmdletBinding()]
param(
    [string]$Model = "",
    [string]$Format = "Q8_0",
    [string]$Pool = "",
    [string]$SdkDir = "",
    # Verify hashes and report what would change, without copying or writing anything.
    [switch]$Check
)

$ErrorActionPreference = "Stop"
$Repo = Split-Path -Parent $PSScriptRoot
$Android = Join-Path $Repo "android"
$Assets = Join-Path $Android "app\src\main\assets"
$Props = Join-Path $Android "gradle.properties"
$Utf8NoBom = New-Object System.Text.UTF8Encoding($false)

function Get-Sha256([string]$Path) {
    (Get-FileHash -LiteralPath $Path -Algorithm SHA256).Hash.ToLowerInvariant()
}

function Read-Json([string]$Path) {
    [IO.File]::ReadAllText($Path, $Utf8NoBom) | ConvertFrom-Json
}

# ---------------------------------------------------------------- expected hashes (from results)
$quant = Read-Json (Join-Path $Repo "benchmarks\results\quant_files.json")
$entry = $quant.files.$Format
if ($null -eq $entry) { throw "quant_files.json has no format '$Format'" }
$modelName = $entry.path
$modelExpected = $entry.sha256
$poolExpected = (Read-Json (Join-Path $Repo "benchmarks\steering\game_pool_meta.json")).pool_sha256

if ($Model -eq "") { $Model = Join-Path $Repo "build\partb\$modelName" }
if ($Pool -eq "") { $Pool = Join-Path $Repo "benchmarks\steering\game_pool.jsonl" }
foreach ($f in @($Model, $Pool)) {
    if (-not (Test-Path -LiteralPath $f)) { throw "not found: $f" }
}

# ---------------------------------------------------------------- verify sources
Write-Host "model  $Model"
$modelSha = Get-Sha256 $Model
if ($modelSha -ne $modelExpected) {
    throw "model SHA-256 $modelSha does not match quant_files.json $Format ($modelExpected)"
}
Write-Host "       sha256 $modelSha  matches quant_files.json $Format"
Write-Host "pool   $Pool"
$poolSha = Get-Sha256 $Pool
if ($poolSha -ne $poolExpected) {
    throw "pool SHA-256 $poolSha does not match game_pool_meta.json ($poolExpected)"
}
Write-Host "       sha256 $poolSha  matches game_pool_meta.json"

# ---------------------------------------------------------------- copy assets
$copies = @(@{ Src = $Model; Name = $modelName; Sha = $modelSha }, @{ Src = $Pool; Name = "game_pool.jsonl"; Sha = $poolSha })
if (-not $Check) { New-Item -ItemType Directory -Force -Path $Assets | Out-Null }
foreach ($c in $copies) {
    $dst = Join-Path $Assets $c.Name
    if ((Test-Path -LiteralPath $dst) -and ((Get-Sha256 $dst) -eq $c.Sha)) {
        Write-Host "asset  $($c.Name) already staged"
        continue
    }
    if ($Check) { Write-Host "asset  $($c.Name) would be copied"; continue }
    $tmp = "$dst.tmp"
    Copy-Item -LiteralPath $c.Src -Destination $tmp -Force
    if ((Get-Sha256 $tmp) -ne $c.Sha) { Remove-Item -LiteralPath $tmp -Force; throw "copy of $($c.Name) is corrupt" }
    Move-Item -LiteralPath $tmp -Destination $dst -Force
    Write-Host "asset  $($c.Name) copied"
}
# Other model files in assets would bloat the APK; report them, never delete them.
Get-ChildItem -LiteralPath $Assets -Filter *.gguf -ErrorAction SilentlyContinue |
    Where-Object { $_.Name -ne $modelName } |
    ForEach-Object { Write-Warning "extra model in assets (not shipped by ADR-025): $($_.Name)" }

# ---------------------------------------------------------------- gradle.properties
$want = [ordered]@{ "edgelm.modelFile" = $modelName; "edgelm.modelSha256" = $modelSha; "edgelm.poolSha256" = $poolSha }
$lines = [IO.File]::ReadAllText($Props, $Utf8NoBom) -split "\r?\n"
if ($lines[-1] -eq "") { $lines = $lines[0..($lines.Count - 2)] }
$changed = $false
foreach ($k in $want.Keys) {
    $line = "$k=$($want[$k])"
    $i = [Array]::FindIndex([string[]]$lines, [Predicate[string]] { param($l) $l.StartsWith("$k=") })
    if ($i -ge 0) {
        if ($lines[$i] -ne $line) { $lines[$i] = $line; $changed = $true }
    } else {
        $lines += $line; $changed = $true
    }
}
if (-not $changed) {
    Write-Host "props  gradle.properties already pinned"
} elseif ($Check) {
    Write-Host "props  gradle.properties would be updated"
} else {
    [IO.File]::WriteAllText($Props, (($lines -join "`n") + "`n"), $Utf8NoBom)
    Write-Host "props  gradle.properties updated"
}

# ---------------------------------------------------------------- local.properties
$local = Join-Path $Android "local.properties"
if (-not (Test-Path -LiteralPath $local)) {
    if ($SdkDir -eq "") {
        $SdkDir = if ($env:ANDROID_HOME) { $env:ANDROID_HOME } else { Join-Path $env:LOCALAPPDATA "Android\Sdk" }
    }
    if (-not (Test-Path -LiteralPath $SdkDir)) {
        Write-Warning "Android SDK not found at $SdkDir; pass -SdkDir or write android\local.properties yourself"
    } elseif ($Check) {
        Write-Host "local  local.properties would be written (sdk.dir=$SdkDir)"
    } else {
        $escaped = $SdkDir.Replace("\", "\\").Replace(":", "\:")
        [IO.File]::WriteAllText($local, "sdk.dir=$escaped`n", $Utf8NoBom)
        Write-Host "local  local.properties written"
    }
}
Write-Host "done. Next: cd android; .\gradlew testDebugUnitTest assembleRelease"
