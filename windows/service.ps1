# Photool running from the moment Windows starts, before anyone signs in. Run by
# service.bat:  install | remove | start | stop | status
#
# A task in Task Scheduler, not an entry in Services: a Python program can only be
# one of those through a wrapper someone else maintains, and what people want from
# a service (starts with the computer, no sign-in, no window, started again if it
# dies) a task does by itself.
#
# It runs as the person who installs it, without their password being stored (S4U),
# and without administrator rights. Two things follow from S4U: folders on other
# computers, and drive letters mapped to them, cannot be reached; and there is no
# tray icon, since nobody's desktop is there to show it on.
param([string]$Action = 'status', [string]$User = '', [string]$Venv = '')

$ErrorActionPreference = 'Stop'
$TaskName = 'Photool'
$Root = Split-Path -Parent $PSScriptRoot
$Serve = Join-Path $Root 'backend\serve.py'
if (-not $User) { $User = [Security.Principal.WindowsIdentity]::GetCurrent().Name }
if (-not $Venv) { $Venv = Join-Path $env:USERPROFILE 'photool-env\venv' }
$Pyw = Join-Path $Venv 'Scripts\pythonw.exe'

function New-PhotoolTask {
    $settings = New-ScheduledTaskSettingsSet -AllowStartIfOnBatteries -DontStopIfGoingOnBatteries `
        -ExecutionTimeLimit ([TimeSpan]::Zero) -MultipleInstances IgnoreNew -StartWhenAvailable `
        -RestartCount 3 -RestartInterval (New-TimeSpan -Minutes 1)
    # The scheduler's own default is below normal, which makes every photo slower.
    $settings.Priority = 5
    New-ScheduledTask -Description 'Photool, the photo library, started with Windows. Made by service.bat.' `
        -Action (New-ScheduledTaskAction -Execute $Pyw -Argument "`"$Serve`" --background --no-tray" -WorkingDirectory "$Root\backend") `
        -Trigger (New-ScheduledTaskTrigger -AtStartup) `
        -Principal (New-ScheduledTaskPrincipal -UserId $User -LogonType S4U -RunLevel Limited) `
        -Settings $settings
}

# This folder's server, whoever started it. The watcher goes first in each round,
# or it would start the worker again.
function Stop-Photool {
    if (Get-ScheduledTask -TaskName $TaskName -ErrorAction SilentlyContinue) { Stop-ScheduledTask -TaskName $TaskName }
    foreach ($round in 1..5) {
        $found = @(Get-CimInstance Win32_Process -Filter "Name like 'python%'" | Where-Object { $_.CommandLine -and $_.CommandLine.Contains($Serve) })
        if (-not $found) { return }
        $found | Sort-Object { $_.CommandLine -match '--worker' } | ForEach-Object { Stop-Process -Id $_.ProcessId -Force -ErrorAction SilentlyContinue }
        Start-Sleep -Milliseconds 500
    }
}

function Start-Photool {
    Start-ScheduledTask -TaskName $TaskName
    Write-Host 'Starting. Give it a moment, then open Photool from your desktop.'
}

function Test-Admin {
    ([Security.Principal.WindowsPrincipal][Security.Principal.WindowsIdentity]::GetCurrent()).IsInRole([Security.Principal.WindowsBuiltInRole]::Administrator)
}

if ($Action -eq 'show') { New-PhotoolTask | Export-ScheduledTask; exit 0 }     # what install would make
if ($Action -notin 'install', 'remove', 'start', 'stop', 'status') {
    Write-Host 'Use: service.bat install | remove | start | stop | status'; exit 2
}

if ($Action -ne 'status' -and -not (Test-Admin)) {
    # Only an administrator may add a task that runs with nobody signed in, or stop
    # one. The name and folder go along: the administrator may be someone else.
    Write-Host 'Windows will ask for permission. Choose Yes.'
    $again = "-NoProfile -ExecutionPolicy Bypass -File `"$PSCommandPath`" $Action -User `"$User`" -Venv `"$Venv`""
    try { $p = Start-Process powershell.exe -Verb RunAs -ArgumentList $again -PassThru -Wait; exit $p.ExitCode }
    catch { Write-Host 'Permission was not given, so nothing was changed.'; exit 1 }
}

$code = 0
try {
    switch ($Action) {
        'install' {
            if (-not (Test-Path $Pyw)) { throw 'Run setup.bat first.' }
            $config = Join-Path $Root 'backend\config.yaml'
            if (-not (Test-Path $config)) { throw 'Open Photool once and choose your photo folder first.' }
            $made = New-PhotoolTask
            Stop-Photool
            Register-ScheduledTask -TaskName $TaskName -InputObject $made -Force | Out-Null
            Write-Host 'Photool now starts with Windows, before anyone signs in.'
            Start-Photool
        }
        'remove' {
            Stop-Photool
            if (Get-ScheduledTask -TaskName $TaskName -ErrorAction SilentlyContinue) {
                Unregister-ScheduledTask -TaskName $TaskName -Confirm:$false
                Write-Host 'Photool no longer starts with Windows. Open it from your desktop when you want it.'
            } else { Write-Host 'Photool was not set to start with Windows.' }
        }
        'start' { Start-Photool }
        'stop' { Stop-Photool; Write-Host 'Stopped, until Windows starts again or you run: service.bat start' }
        'status' {
            $task = Get-ScheduledTask -TaskName $TaskName -ErrorAction SilentlyContinue
            if (-not $task) { Write-Host 'Not set to start with Windows. To set it up: service.bat install' }
            else {
                Write-Host "Starts with Windows. State: $($task.State)."
                Write-Host "Runs: $($task.Actions[0].Execute) $($task.Actions[0].Arguments)"
            }
        }
    }
} catch { Write-Host "It did not work: $_" -ForegroundColor Red; $code = 1 }
if ($Action -ne 'status') { Start-Sleep -Seconds 4 }       # its own window, which closes with it
exit $code
