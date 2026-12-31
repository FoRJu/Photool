# Installs what Photool needs and starts it. Run by setup.bat, by double-click;
# safe to run again, after an update or when something went wrong: what is there
# already is kept.
#
#   -NoStart      set everything up, but don't start Photool or open the browser
#   -ShortcutDir  put the shortcut here instead of the desktop and Start menu
#
# Windows PowerShell 5.1, and plain ASCII: without a byte order mark it would read
# anything else wrongly.
param([switch]$NoStart, [string]$ShortcutDir = '')

$ErrorActionPreference = 'Stop'
$ProgressPreference = 'SilentlyContinue'
$Root = Split-Path -Parent $PSScriptRoot
$EnvDir = Join-Path $env:USERPROFILE 'photool-env'
# Outside the project folder on purpose - see dev.bat.
$Venv = Join-Path $EnvDir 'venv'
$Py = Join-Path $Venv 'Scripts\python.exe'
$Pyw = Join-Path $Venv 'Scripts\pythonw.exe'

function Write-Step($n, $text) { Write-Host ''; Write-Host "[$n/5] $text" -ForegroundColor Yellow }
function Write-Ok($text) { Write-Host "      OK: $text" -ForegroundColor Green }

# A program just installed is on the PATH of new windows, not of this one.
function Update-Path {
    $all = @($env:Path) + [Environment]::GetEnvironmentVariable('Path', 'Machine') + [Environment]::GetEnvironmentVariable('Path', 'User')
    $env:Path = (($all -join ';') -split ';' | Where-Object { $_ } | Select-Object -Unique) -join ';'
}

function Install-Package($id, $name, $page, $extra) {
    if (-not (Get-Command winget -ErrorAction SilentlyContinue)) {
        throw "$name is needed, and this Windows has no winget to install it with. Install it from $page and run setup.bat again."
    }
    Write-Host "      Installing $name. If Windows asks for permission, choose Yes."
    & winget install --id $id --exact --source winget --silent --accept-package-agreements --accept-source-agreements @extra | Out-Host
    Update-Path
}

# Run a program quietly and say whether it worked. Its error text must not stop
# this script, which it would with 'Stop' set.
function Test-Run($exe, $arguments) {
    $ErrorActionPreference = 'Continue'
    try { & $exe @arguments 2>$null | Out-Null; return $LASTEXITCODE -eq 0 } catch { return $false }
}

# Python 3.11 to 3.13, 64-bit: the ones every package Photool uses is made for.
# "python" alone may be the Microsoft Store's stand-in, which only opens the Store.
function Find-Python {
    $check = 'import sys, struct; sys.exit(not ((3, 11) <= sys.version_info[:2] <= (3, 13) and struct.calcsize(chr(80)) == 8))'
    $tries = @()
    foreach ($v in '3.12', '3.13', '3.11') { $tries += , @('py', "-$v") }
    foreach ($v in '312', '313', '311') {
        $tries += , @("$env:LOCALAPPDATA\Programs\Python\Python$v\python.exe")
        $tries += , @("$env:ProgramFiles\Python$v\python.exe")
    }
    $tries += , @('python')
    foreach ($t in $tries) {
        if (-not (Get-Command $t[0] -ErrorAction SilentlyContinue)) { continue }
        $before = @($t | Select-Object -Skip 1)
        if (Test-Run $t[0] ($before + @('-c', $check))) { return , $t }
    }
    return $null
}

function Test-Node {
    if (-not (Get-Command node -ErrorAction SilentlyContinue)) { return $false }
    return (Test-Run 'node' @('-e', 'process.exit(parseInt(process.versions.node) >= 18 ? 0 : 1)'))
}

# Through the shell's own interface: the usual WScript.Shell fails on a user name
# that this Windows' code page cannot write, such as a Chinese one on an English PC.
$LinkCode = @'
using System; using System.Text; using System.Runtime.InteropServices; using System.Runtime.InteropServices.ComTypes;
public static class PhotoolLink {
    [ComImport, Guid("00021401-0000-0000-C000-000000000046")] class ShellLink { }
    [ComImport, InterfaceType(ComInterfaceType.InterfaceIsIUnknown), Guid("000214F9-0000-0000-C000-000000000046")]
    interface IShellLinkW {
        void GetPath(IntPtr a, int b, IntPtr c, uint d); void GetIDList(out IntPtr a); void SetIDList(IntPtr a);
        void GetDescription(IntPtr a, int b); void SetDescription([MarshalAs(UnmanagedType.LPWStr)] string s);
        void GetWorkingDirectory(IntPtr a, int b); void SetWorkingDirectory([MarshalAs(UnmanagedType.LPWStr)] string s);
        void GetArguments(IntPtr a, int b); void SetArguments([MarshalAs(UnmanagedType.LPWStr)] string s);
        void GetHotkey(out short a); void SetHotkey(short a); void GetShowCmd(out int a); void SetShowCmd(int a);
        void GetIconLocation(IntPtr a, int b, out int c); void SetIconLocation([MarshalAs(UnmanagedType.LPWStr)] string s, int i);
        void SetRelativePath([MarshalAs(UnmanagedType.LPWStr)] string s, uint a); void Resolve(IntPtr a, uint b);
        void SetPath([MarshalAs(UnmanagedType.LPWStr)] string s);
    }
    public static void Save(string file, string target, string args, string folder, string about, string icon) {
        var link = (IShellLinkW)new ShellLink();
        link.SetPath(target); link.SetArguments(args); link.SetWorkingDirectory(folder); link.SetDescription(about);
        if (icon != "") link.SetIconLocation(icon, 0);
        ((IPersistFile)link).Save(file, true);
    }
}
'@

function New-Shortcut($folder) {
    $icon = Join-Path $EnvDir 'photool.ico'
    if (-not (Test-Path $icon)) { $icon = '' }
    [PhotoolLink]::Save((Join-Path $folder 'Photool.lnk'), $Pyw, "`"$Root\backend\serve.py`" --background --open",
        "$Root\backend", 'Open Photool', $icon)
}

try {
    Write-Host ''
    Write-Host '  Photool setup' -ForegroundColor Yellow
    Write-Host '  This installs what Photool needs. It takes a few minutes, longer on a'
    Write-Host '  slow connection. Your photos are not touched.'

    if (-not (Test-Path "$Root\backend\requirements.txt")) {
        throw 'The rest of Photool is not beside this file. If you opened it from inside the ZIP, right-click the ZIP, choose Extract All, and run setup.bat from the extracted folder.'
    }
    $free = (Get-PSDrive -Name $env:USERPROFILE.Substring(0, 1)).Free
    if ($free -lt 3GB) { throw ('Photool needs about 3 GB free on drive {0}: and there is {1:N1} GB.' -f $env:USERPROFILE[0], ($free / 1GB)) }
    # Windows cannot replace files a running program has open.
    $running = Get-CimInstance Win32_Process -Filter "Name like 'python%'" | Where-Object { $_.CommandLine -and $_.CommandLine.Contains($Venv) -and $_.CommandLine -match 'serve\.py' }
    if ($running) { throw 'Photool is running. Right-click its icon by the clock, choose Quit, and run setup.bat again.' }

    Write-Step 1 'Python'
    $python = Find-Python
    if (-not $python) {
        Install-Package 'Python.Python.3.12' 'Python' 'https://www.python.org/downloads/' @('--scope', 'user')
        $python = Find-Python
    }
    if (-not $python) { throw 'Python could not be installed. Install Python 3.12 (64-bit) from https://www.python.org/downloads/, tick "Add python.exe to PATH", and run setup.bat again.' }
    Write-Ok ($python -join ' ')

    Write-Step 2 'ExifTool (reads camera and lens details)'
    if (-not (Get-Command exiftool -ErrorAction SilentlyContinue)) {
        try { Install-Package 'OliverBetz.ExifTool' 'ExifTool' 'https://exiftool.org' @() } catch { Write-Host "      $_" }
    }
    if (Get-Command exiftool -ErrorAction SilentlyContinue) { Write-Ok 'found' }
    else { Write-Host '      Not installed. Photool works without it, but shows fewer camera details. See https://exiftool.org' }

    Write-Step 3 "Photool's Python packages (the longest step)"
    if (-not (Test-Path $Py)) {
        New-Item -ItemType Directory -Force $EnvDir | Out-Null
        $before = @($python | Select-Object -Skip 1)
        & $python[0] @before -m venv $Venv
        if ($LASTEXITCODE -ne 0) { throw "Python could not make its folder at $Venv." }
    }
    & $Py -m pip install --disable-pip-version-check --quiet --log "$EnvDir\setup.log" -r "$Root\backend\requirements.txt"
    if ($LASTEXITCODE -ne 0) { throw "The Python packages could not be installed. Is the internet working? Details: $EnvDir\setup.log" }
    # What was installed, for serve.bat to see when an update asks for more.
    Copy-Item "$Root\backend\requirements.txt" "$Venv\photool-requirements.txt" -Force
    Write-Ok 'installed'

    Write-Step 4 "Photool's page"
    $stale = "import sys; sys.path.insert(0, 'backend'); import serve; sys.exit(serve.page_is_stale())"
    Push-Location $Root
    try {
        if (Test-Run $Py @('-c', $stale)) { Write-Ok 'already built' }
        else {
            if (-not (Test-Node)) {
                Install-Package 'OpenJS.NodeJS.LTS' 'Node.js' 'https://nodejs.org' @()
                if (-not (Test-Node)) { throw 'Node.js could not be installed. Install the LTS version from https://nodejs.org and run setup.bat again.' }
            }
            $env:BROWSERSLIST_IGNORE_OLD_DATA = '1'
            Push-Location frontend
            try {
                & npm.cmd install --no-fund --no-audit --no-update-notifier --loglevel=error
                if ($LASTEXITCODE -ne 0) { throw 'The parts of the page could not be downloaded. Check the internet connection and run setup.bat again.' }
                & npm.cmd run build --silent -- --logLevel error
                if ($LASTEXITCODE -ne 0) { throw 'The page could not be built. Run setup.bat again; if it fails again, copy the text above into a bug report.' }
            } finally { Pop-Location }
            Write-Ok 'built'
        }
    } finally { Pop-Location }

    Write-Step 5 'Shortcuts'
    $icon = "import sys; sys.path.insert(0, 'backend'); import io, app_icon; from PIL import Image; Image.open(io.BytesIO(app_icon.png(512))).save(sys.argv[1], sizes=[(16, 16), (32, 32), (48, 48), (256, 256)])"
    Push-Location $Root
    try { Test-Run $Py @('-c', $icon, "$EnvDir\photool.ico") | Out-Null } finally { Pop-Location }
    try {
        Add-Type -TypeDefinition $LinkCode
        if ($ShortcutDir) { New-Shortcut $ShortcutDir }
        else {
            New-Shortcut ([Environment]::GetFolderPath('Desktop'))
            New-Shortcut ([Environment]::GetFolderPath('Programs'))
        }
        Write-Ok 'Photool is on your desktop and in the Start menu'
    } catch { Write-Host "      The shortcut could not be made. Open Photool with serve.bat instead. ($_)" }

    Write-Host ''
    Write-Host '  Done.' -ForegroundColor Green
    if (-not $NoStart) {
        Write-Host '  Your browser opens in a moment, to ask where your photos are.'
        Start-Process $Pyw -ArgumentList "`"$Root\backend\serve.py`" --background --open" -WorkingDirectory "$Root\backend"
        Start-Sleep -Seconds 4
    }
    exit 0
} catch {
    Write-Host ''
    Write-Host '  Setup stopped:' -ForegroundColor Red
    Write-Host "  $_"
    Write-Host ''
    Write-Host '  Nothing is broken. Fix that, then double-click setup.bat again: it carries on from here.'
    exit 1
}
