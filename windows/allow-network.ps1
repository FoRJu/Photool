# Lets phones and other computers on the home network reach Photool through Windows
# Firewall. Run by allow-network.bat.
#
# The first time Photool listens on the network Windows asks about it; closing that
# question, or answering No, leaves a rule that blocks it, and nothing says so. This
# takes away the blocking rules for the Python Photool runs on, and allows Photool's
# port on private networks only.   -Show says what it would do and changes nothing.
param([string]$Venv = '', [switch]$Show)

$ErrorActionPreference = 'Stop'
$RuleName = 'Photool (home network)'
$Root = Split-Path -Parent $PSScriptRoot
if (-not $Venv) { $Venv = Join-Path $env:USERPROFILE 'photool-env\venv' }

$admin = ([Security.Principal.WindowsPrincipal][Security.Principal.WindowsIdentity]::GetCurrent()).IsInRole([Security.Principal.WindowsBuiltInRole]::Administrator)
if (-not $Show -and -not $admin) {
    Write-Host 'Windows will ask for permission. Choose Yes.'
    try { $p = Start-Process powershell.exe -Verb RunAs -ArgumentList "-NoProfile -ExecutionPolicy Bypass -File `"$PSCommandPath`" -Venv `"$Venv`"" -PassThru -Wait; exit $p.ExitCode }
    catch { Write-Host 'Permission was not given, so nothing was changed.'; exit 1 }
}

$code = 0
try {
    $py = Join-Path $Venv 'Scripts\python.exe'
    if (-not (Test-Path $py)) { throw 'Run setup.bat first.' }
    # The venv's python.exe only starts the real one, which is what the firewall sees.
    $home_ = (& $py -c 'import sys; print(sys.base_prefix)').Trim()
    $programs = @("$home_\python.exe", "$home_\pythonw.exe")
    $port = 8000
    $config = Join-Path $Root 'backend\config.yaml'
    if ((Test-Path $config) -and ((Get-Content $config -Raw) -match '(?m)^port:\s*(\d+)')) { $port = [int]$Matches[1] }

    $blocking = @(Get-NetFirewallApplicationFilter | Where-Object { $programs -contains $_.Program } |
        Get-NetFirewallRule | Where-Object { $_.Direction -eq 'Inbound' -and $_.Action -eq 'Block' })
    if ($Show) {
        Write-Host "Would remove $($blocking.Count) blocking rule(s) for: $($programs -join ', ')"
        Write-Host "Would allow TCP port $port on private networks"
    } else {
        $blocking | Remove-NetFirewallRule
        Get-NetFirewallRule -DisplayName $RuleName -ErrorAction SilentlyContinue | Remove-NetFirewallRule
        foreach ($program in $programs) {
            New-NetFirewallRule -DisplayName $RuleName -Direction Inbound -Action Allow -Program $program -Protocol TCP -LocalPort $port -Profile Private | Out-Null
        }
        Write-Host 'Devices on your home network can now reach Photool.' -ForegroundColor Green
    }
    $public = @(Get-NetConnectionProfile | Where-Object { $_.NetworkCategory -eq 'Public' -and $_.IPv4Connectivity -eq 'Internet' })
    if ($public) {
        Write-Host ''
        Write-Host 'One thing left: Windows treats your network as Public, which still blocks other devices.'
        Write-Host 'If this is your home network: Settings > Network & internet > your connection > Private network.'
    }
} catch { Write-Host "It did not work: $_" -ForegroundColor Red; $code = 1 }
if (-not $Show) { Write-Host ''; Write-Host 'This window closes in 15 seconds.'; Start-Sleep -Seconds 15 }
exit $code
