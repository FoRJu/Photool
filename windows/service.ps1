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
param([string]$Action = 'status', [string]$User = '', [string]$Venv = '', [int]$WaitSeconds = 600, [switch]$Elevated)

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

# The port opens only when Photool is ready, which with a large library on a slow
# drive can take minutes: say so, or it looks as if nothing happened.
function Wait-Photool {
    $port = 8000
    $config = Join-Path $Root 'backend\config.yaml'
    if ((Test-Path $config) -and ((Get-Content $config -Raw) -match '(?m)^port:\s*(\d+)')) { $port = [int]$Matches[1] }
    Write-Host 'Starting Photool. A large library can take a few minutes. You can close this window; it carries on.'
    $clock = [Diagnostics.Stopwatch]::StartNew()
    $said = 0
    while ($clock.Elapsed.TotalSeconds -lt $WaitSeconds) {
        $client = New-Object Net.Sockets.TcpClient
        try { $client.Connect('127.0.0.1', $port); Write-Host "Photool is ready: http://localhost:$port" -ForegroundColor Green; return 0 }
        catch { } finally { $client.Close() }
        # A task that ended by itself will not open the port however long we wait.
        $task = Get-ScheduledTask -TaskName $TaskName -ErrorAction SilentlyContinue
        if ($clock.Elapsed.TotalSeconds -gt 10 -and $task -and $task.State -ne 'Running') {
            Write-Host 'Photool stopped while starting. serve.log, in the .photomanager folder with your photos, says why.' -ForegroundColor Red
            return 1
        }
        if ($clock.Elapsed.TotalSeconds -ge $said + 15) { $said = [int]$clock.Elapsed.TotalSeconds; Write-Host "  still starting ($said s)" }
        Start-Sleep -Milliseconds 500
    }
    Write-Host "Photool has not answered after $([int]($WaitSeconds / 60)) minutes. serve.log, in the .photomanager folder with your photos, says what it is doing." -ForegroundColor Red
    return 1
}

function Test-Admin {
    ([Security.Principal.WindowsPrincipal][Security.Principal.WindowsIdentity]::GetCurrent()).IsInRole([Security.Principal.WindowsBuiltInRole]::Administrator)
}

if ($Action -eq 'wait') { exit (Wait-Photool) }                               # start, once it is started
if ($Action -eq 'show') { New-PhotoolTask | Export-ScheduledTask; exit 0 }     # what install would make
if ($Action -notin 'install', 'remove', 'start', 'stop', 'status') {
    Write-Host 'Use: service.bat install | remove | start | stop | status'; exit 2
}

if ($Action -ne 'status' -and -not (Test-Admin)) {
    # Only an administrator may add a task that runs with nobody signed in, or stop
    # one. The name and folder go along: the administrator may be someone else.
    Write-Host 'Windows will ask for permission. Choose Yes.'
    $again = "-NoProfile -ExecutionPolicy Bypass -File `"$PSCommandPath`" $Action -User `"$User`" -Venv `"$Venv`" -Elevated"
    try { $p = Start-Process powershell.exe -Verb RunAs -ArgumentList $again -PassThru -Wait }
    catch { Write-Host 'Permission was not given, so nothing was changed.'; exit 1 }
    if ($p.ExitCode -ne 0) { Write-Host 'It did not work.' -ForegroundColor Red; exit $p.ExitCode }
    # Its window has closed: wait here, where the person can see it.
    if ($Action -in 'install', 'start') { exit (Wait-Photool) }
    exit 0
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
            Start-ScheduledTask -TaskName $TaskName
        }
        'remove' {
            Stop-Photool
            if (Get-ScheduledTask -TaskName $TaskName -ErrorAction SilentlyContinue) {
                Unregister-ScheduledTask -TaskName $TaskName -Confirm:$false
                Write-Host 'Photool no longer starts with Windows. Open it from your desktop when you want it.'
            } else { Write-Host 'Photool was not set to start with Windows.' }
        }
        'start' { Start-ScheduledTask -TaskName $TaskName; Write-Host 'Starting.' }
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
if ($Elevated) { Start-Sleep -Seconds 4 }                  # its own window, which closes with it
elseif ($code -eq 0 -and $Action -in 'install', 'start') { $code = Wait-Photool }
exit $code
