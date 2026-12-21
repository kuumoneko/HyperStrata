#requires -Version 5.1
<#
A/B benchmark of strata-poly.exe across the 4 poly.15 environment configurations
on Qwen3.6 and Qwen4 local GGUF models.

Configurations (per model):
  baseline         STRATA_POLY_Q8_TC=0, STRATA_POLY_Q8_PLANES=0, CPU_IQ8/DENSE_TC removed
  default_q8_tc    all 4 overrides removed (engine defaults: Q8_TC + Q8_PLANES ON)
  cpu_iq8_only     STRATA_POLY_Q8_TC=0, STRATA_POLY_Q8_PLANES=0, STRATA_POLY_CPU_IQ8=1
  full_sm89_optin  Q8_TC/Q8_PLANES removed (ON), STRATA_POLY_CPU_IQ8=1, STRATA_POLY_DENSE_TC=1

Note: strata-poly has no text "--prompt" CLI flag; a fixed prompt is supplied as
token IDs via --tokens (engine one-shot mode). Use -PromptTokens or -PromptFile
to supply real tokenizer IDs from either model's tokenizer if desired.

DOES NOT modify any source, settings or model files. Only writes under -OutDir.
#>
[CmdletBinding()]
param(
    [string]$Exe = '',
    [string]$Qwen36Model = 'E:\models\Qwen3.6-35B-A3B-UD-IQ4_XS.gguf',
    [string]$Qwen4Model  = 'E:\models\Qwen4-35B-A3B-GSQ-RCO-Q3\Swift-Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf',
    [string]$OutDir = '',
    [int]$MaxTokens = 512,
    [int]$WarmupTokens = 16,
    [int]$MaxContext = 32768,
    [int]$Window = 8,
    [string]$Kv = 'q4_0',
    [int]$Threads = 8,
    [string]$Temperature = '0',
    [string]$PromptTokens = '',
    [string]$PromptFile = '',
    [switch]$SkipWarmup,
    [string[]]$Models = @('Qwen3.6', 'Qwen4')
)

$ErrorActionPreference = 'Stop'

# $PSScriptRoot is empty inside param() defaults under Windows PowerShell 5.1 -File,
# so resolve the script folder and defaults here in the body.
$scriptDir = $PSScriptRoot
if (-not $scriptDir) { $scriptDir = Split-Path -Parent $MyInvocation.MyCommand.Path }
if (-not $scriptDir) { $scriptDir = (Get-Location).Path }
if (-not $Exe)    { $Exe    = Join-Path $scriptDir 'build-qwen4\Release\strata-poly.exe' }
if (-not $OutDir) { $OutDir = Join-Path $scriptDir 'logs' }

$envNames = @('STRATA_POLY_Q8_TC', 'STRATA_POLY_Q8_PLANES', 'STRATA_POLY_CPU_IQ8', 'STRATA_POLY_DENSE_TC')

# Save the caller's original values so every run can be cleanly restored.
$script:OrigEnv = @{}
foreach ($n in $envNames) {
    $script:OrigEnv[$n] = [Environment]::GetEnvironmentVariable($n, 'Process')
}

function Set-RunEnv {
    param([hashtable]$Overrides)
    foreach ($n in $envNames) {
        if ($Overrides.ContainsKey($n) -and $null -ne $Overrides[$n]) {
            [Environment]::SetEnvironmentVariable($n, [string]$Overrides[$n], 'Process')
        } else {
            [Environment]::SetEnvironmentVariable($n, $null, 'Process')
        }
    }
}

function Restore-OriginalEnv {
    foreach ($n in $envNames) {
        $v = $script:OrigEnv[$n]
        if ($null -eq $v -or $v -eq '') {
            [Environment]::SetEnvironmentVariable($n, $null, 'Process')
        } else {
            [Environment]::SetEnvironmentVariable($n, [string]$v, 'Process')
        }
    }
}

function Get-DefaultPromptIds {
    param([int]$Count = 512)
    # Fixed, deterministic token-ID sequence (valid range for both Qwen vocabularies).
    $base = @(9707, 1879, 113, 198, 3838, 374, 279, 264, 4547, 315, 279, 6722, 13, 198,
              9707, 1879, 113, 198, 323, 334, 564, 311, 9595, 264, 4294, 13, 198)
    $ids = New-Object System.Collections.Generic.List[int]
    while ($ids.Count -lt $Count) {
        foreach ($w in $base) {
            if ($ids.Count -lt $Count) { $ids.Add([int]$w) }
        }
    }
    return ($ids -join ',')
}

function Get-EngineMetrics {
    param([string]$Text)
    $pp = 'N/A'; $dec = 'N/A'; $hit = 'N/A'
    if (-not [string]::IsNullOrEmpty($Text)) {
        $m = [regex]::Match($Text,
            'prompt\s+(\d+)\s+tokens\s+([0-9]+(?:\.[0-9]+)?)\s+tok/s,\s*generated\s+(\d+)\s+tokens\s+([0-9]+(?:\.[0-9]+)?)\s+tok/s')
        if ($m.Success) {
            $pp  = $m.Groups[2].Value
            $dec = $m.Groups[4].Value
        }
        $h = [regex]::Match($Text, 'experts\s+from\s+VRAM\s+([0-9]+(?:\.[0-9]+)?)%')
        if ($h.Success) { $hit = $h.Groups[1].Value + '%' }
    }
    return [pscustomobject]@{ Pp = $pp; Decode = $dec; Hit = $hit }
}

function Invoke-EngineRun {
    param(
        [string]$ExePath,
        [string]$Arguments,
        [string]$WorkDir,
        [string]$StdOutPath,
        [string]$StdErrPath
    )
    $p = Start-Process -FilePath $ExePath -ArgumentList $Arguments -WorkingDirectory $WorkDir `
        -NoNewWindow -PassThru -Wait -RedirectStandardOutput $StdOutPath -RedirectStandardError $StdErrPath
    $p.Refresh()
    return $p.ExitCode
}

# ---- validate inputs -------------------------------------------------------
if (-not (Test-Path -LiteralPath $Exe)) {
    throw "strata-poly.exe not found: $Exe"
}
if (-not (Test-Path -LiteralPath $OutDir)) {
    New-Item -ItemType Directory -Path $OutDir -Force | Out-Null
}
$OutDir = (Resolve-Path -LiteralPath $OutDir).Path

$allModels = [ordered]@{
    'Qwen3.6' = $Qwen36Model
    'Qwen4'   = $Qwen4Model
}

# ---- prompt tokens (fixed across models & configs) -------------------------
if ($PromptFile -ne '') {
    if (-not (Test-Path -LiteralPath $PromptFile)) { throw "PromptFile not found: $PromptFile" }
    $tokensRaw = (Get-Content -Raw -LiteralPath $PromptFile).Trim()
} elseif ($PromptTokens -ne '') {
    $tokensRaw = $PromptTokens.Trim()
} else {
    $tokensRaw = Get-DefaultPromptIds -Count 512
}

# Long ID lists go through @FILE to stay well under the Windows 32K command line.
$tokenArg = $tokensRaw
$promptIdFile = $null
if ($tokensRaw.Length -gt 24000) {
    $promptIdFile = Join-Path $OutDir 'ab_prompt_ids.txt'
    Set-Content -LiteralPath $promptIdFile -Value $tokensRaw -Encoding ASCII
    $tokenArg = '@' + $promptIdFile
}

$configs = @(
    @{ Name = 'baseline';        Env = @{ STRATA_POLY_Q8_TC = '0'; STRATA_POLY_Q8_PLANES = '0' } },
    @{ Name = 'default_q8_tc';   Env = @{} },
    @{ Name = 'cpu_iq8_only';    Env = @{ STRATA_POLY_Q8_TC = '0'; STRATA_POLY_Q8_PLANES = '0'; STRATA_POLY_CPU_IQ8 = '1' } },
    @{ Name = 'full_sm89_optin'; Env = @{ STRATA_POLY_CPU_IQ8 = '1'; STRATA_POLY_DENSE_TC = '1' } }
)

function Build-Arguments {
    param([string]$ModelPath, [string]$TokArg, [int]$MaxNew)
    $parts = @(
        '--model', ('"' + $ModelPath + '"'),
        '--tokens', $TokArg,
        '--max-new', [string]$MaxNew,
        '--max-context', [string]$MaxContext,
        '--kv', $Kv,
        '--window', [string]$Window,
        '--temperature', $Temperature
    )
    if ($Threads -gt 0) { $parts += @('--threads', [string]$Threads) }
    return ($parts -join ' ')
}

$workDir = Split-Path -Parent $Exe
$rows = New-Object System.Collections.Generic.List[object]

try {
    foreach ($modelName in $Models) {
        if (-not $allModels.Contains($modelName)) {
            throw "Unknown model '$modelName'. Known: $($allModels.Keys -join ', ')"
        }
        $modelPath = $allModels[$modelName]
        if (-not (Test-Path -LiteralPath $modelPath)) {
            throw "Model not found: $modelPath"
        }

        foreach ($cfg in $configs) {
            $cfgName = $cfg.Name
            $logPath = Join-Path $OutDir ("ab_{0}_{1}.log" -f $modelName, $cfgName)
            Write-Host ("[run] model={0} config={1}" -f $modelName, $cfgName)

            try {
                # 1. Warm-up pass (discarded), same environment/config.
                if (-not $SkipWarmup -and $WarmupTokens -gt 0) {
                    $wOut = Join-Path $OutDir '_warmup.out.tmp'
                    $wErr = Join-Path $OutDir '_warmup.err.tmp'
                    Set-RunEnv -Overrides $cfg.Env
                    try {
                        $wArgs = Build-Arguments -ModelPath $modelPath -TokArg $tokenArg -MaxNew $WarmupTokens
                        [void](Invoke-EngineRun -ExePath $Exe -Arguments $wArgs -WorkDir $workDir -StdOutPath $wOut -StdErrPath $wErr)
                    } finally {
                        Restore-OriginalEnv
                        Remove-Item -LiteralPath $wOut, $wErr -Force -ErrorAction SilentlyContinue
                    }
                }

                # 2. Timed run; capture stdout + stderr into the per-run log.
                $tmpOut = Join-Path $OutDir ("ab_{0}_{1}.out.tmp" -f $modelName, $cfgName)
                $tmpErr = Join-Path $OutDir ("ab_{0}_{1}.err.tmp" -f $modelName, $cfgName)
                Set-RunEnv -Overrides $cfg.Env
                try {
                    $runArgs = Build-Arguments -ModelPath $modelPath -TokArg $tokenArg -MaxNew $MaxTokens
                    $exit = Invoke-EngineRun -ExePath $Exe -Arguments $runArgs -WorkDir $workDir -StdOutPath $tmpOut -StdErrPath $tmpErr
                } finally {
                    Restore-OriginalEnv
                }

                $errText = ''
                $outText = ''
                if (Test-Path -LiteralPath $tmpErr) { $errText = Get-Content -Raw -LiteralPath $tmpErr }
                if (Test-Path -LiteralPath $tmpOut) { $outText = Get-Content -Raw -LiteralPath $tmpOut }
                $merged = ($errText + "`r`n" + $outText)
                Set-Content -LiteralPath $logPath -Value $merged -Encoding UTF8
                Remove-Item -LiteralPath $tmpOut, $tmpErr -Force -ErrorAction SilentlyContinue

                $metrics = Get-EngineMetrics -Text $errText
                $rows.Add([pscustomobject]@{
                    Model     = $modelName
                    Config    = $cfgName
                    Pp        = $metrics.Pp
                    Decode    = $metrics.Decode
                    Hit       = $metrics.Hit
                    LogFile   = $logPath
                    ExitCode  = $exit
                })
            } finally {
                Restore-OriginalEnv
            }
        }
    }
} finally {
    Restore-OriginalEnv
    if ($promptIdFile -and (Test-Path -LiteralPath $promptIdFile)) {
        Remove-Item -LiteralPath $promptIdFile -Force -ErrorAction SilentlyContinue
    }
}

Write-Host ''
if ($rows.Count -gt 0) {
    $rows | Format-Table -AutoSize -Property `
        @{ Label = 'Model';        Expression = { $_.Model } },
        @{ Label = 'Config';       Expression = { $_.Config } },
        @{ Label = 'PP tok/s';     Expression = { $_.Pp } },
        @{ Label = 'Decode tok/s'; Expression = { $_.Decode } },
        @{ Label = 'Cache Hit %';  Expression = { $_.Hit } },
        @{ Label = 'Log File';     Expression = { $_.LogFile } } |
        Out-String -Width 4096 | Write-Host
} else {
    Write-Host 'No benchmark runs were executed.'
}
