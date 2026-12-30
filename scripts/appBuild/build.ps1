# LumaViewPro Build Script
#
# SETUP (one time):
#   1. Install tools: Python 3.12 or 3.13, Git, WiX 6.x
#      The installer is built on 3.13; 3.14 is not yet a build Python.
#      (dotnet tool install --global wix --version 6.0.0)
#      The version is required, not advisory: this script refuses anything
#      but 6.x, because a v7-built bundle installs fine on the build box
#      and then fails at every customer install with 0x80070057.
#   2. Put dependencies in dependencies\ next to this script (see dependencies\README.md)
#
# USAGE:
#   .\build.ps1                          # interactive branch selection
#   .\build.ps1 -Branch 4.0.0           # specific branch
#   .\build.ps1 -Sign                    # a signed build (thumbprint.txt)
#   .\build.ps1 -Engineering 3.0-firmware
#                                        # the engineering build: LumaViewPro
#                                        # with the engineering plugin inside,
#                                        # from this Firmware branch, tag or
#                                        # commit; needs read access to that
#                                        # repository. Never for a customer
#   .\build.ps1 -SignClassicDriver       # sign the Classic driver package in
#                                        # the branch's fresh clone and leave
#                                        # it in exe_artifacts; no build
#   .\build.ps1 -SignCommittedBinaries   # sign the Windows binaries the
#                                        # branch commits (a rebuilt libusb)
#                                        # in its fresh clone and leave them
#                                        # in exe_artifacts; no build
#
# Output: <build_dir>\exe_artifacts\LumaViewPro-X.X.X_<yyyyMMdd_HHmmss>\

param(
    [string]$Branch = "",
    [ValidateSet("Dev", "Release")]
    [string]$BuildType = "",
    [switch]$Sign,
    [string]$Engineering = "",
    [switch]$SignClassicDriver,
    [switch]$SignCommittedBinaries
)

$ErrorActionPreference = "Stop"

# Bump on every load-bearing change to this file. A branch that cannot be
# built correctly by an older copy raises scripts\appBuild\MIN_BUILD_SCRIPT_VERSION
# to match, and the check after the clone stops the build.
#
# v2: writes version.txt line 5 (the build ID). A branch whose lvp_logger
# reads that line cannot be built by v1 -- the exe would come out with no
# build identity and say so, which is the silent gap v2 exists to close.
#
# v3: the build ID moves OUT of version.txt into its own build_id.txt, and
# the build stops rewriting version.txt at all. v2 rewrote it with
# `Set-Content -Encoding UTF8`, which on Windows PowerShell 5.1 means
# UTF-8 WITH a byte-order mark. lvp_logger reads line 1 as the app's own
# name and uses it for the Documents folder and the TIFF Software tag, so
# the BOM shipped in 4.0.0-beta29 as a garbled title bar, a fresh data
# folder that orphaned the user's settings, and `TIFF strings must be
# 7-bit ASCII` on every save. A diagnostic has no business sharing a file
# with a path-critical string; v2 must not build this branch.
#
# v4: the clone's commit is written into .git_archival.txt, which the release
# spec bundles, so the installed banner's Git: line names the commit through
# LVP's one reader. A v3 build of this branch ships with Git: unknown.
#
# v5: the venv is built from requirements-build.txt (the app's requirements
# plus the pinned PyInstaller and its hooks), no longer requirements-dev.txt,
# and a cached venv is rebuilt when the branch's requirements change. v4
# installs the dev file, so the test runner, linter and profiler sit in the
# venv PyInstaller packs from, where any library's optional import can collect
# one into the installer (scipy's and scikit-image's testers import pytest).
#
# v6: PyInstaller's DEBUG output and the pip freeze are written to their own
# files beside the warn file and TOCs, and the console shows PyInstaller at
# INFO and above. v5 left them only in the transcript, and a second build in
# one Windows PowerShell 5.1 window transcribed no native program's output,
# so that build kept no record of what it packed or where each binary came
# from.
#
# v7: the FX2's driver package is the repo's INF, its DriverVer stamped with
# the build's date and the installer version, carried by every build. v6
# reads an INF staged by hand in dependencies\fx2\, unstamped, so its
# package loses to any Zadig binding made after 2024-01-01.
#
# v8: a signing certificate, configured by its thumbprint in
# dependencies\signing\thumbprint.txt, signs the app, the driver step, the
# FX2 driver's catalog, the MSI and the bundle, and only a signed build
# carries the Lumascope Classic driver: Windows accepts a driver package only
# with a signed catalog. The MSI no longer installs the driver (the app's
# Repair does, where Windows can ask the person); it only uninstalls it. A v7
# build of this branch ships an unsigned package that never installs.
#
# v9: the setup bundle runs a one-file build of the driver step after the
# MSI, which takes the Lumascope Classic's USB identities at install, and
# names LumaViewPro's install folder once for the MSI and that step. A v8
# build of this branch signs and carries the package but chains no step, so
# a Classic PC is left on LumaView's driver until Repair. -SignClassicDriver
# <checkout> signs the Classic driver package in a local checkout, for
# commit, and builds nothing.
#
# v10: a build is signed only when asked (-Sign, or yes at the question an
# interactive run asks when thumbprint.txt is present); v9 signed every build
# while the file was on the box, spending signatures on every bench build.
# -SignClassicDriver is a switch that signs the package in the build's own
# clone of the selected branch, verifies it, and leaves it in exe_artifacts,
# where v9 needed a checkout kept by hand and left its INF dated after a
# failed signature.
#
# v11: every way out of a run closes its transcript. v10 closed it only on
# its two success paths, so after a failed run the commands typed next in the
# same window were recorded into that run's log. A v10 copy still builds this
# branch correctly, so MIN_BUILD_SCRIPT_VERSION is unchanged.
#
# v12: -SignClassicDriver writes the driver's own version, the committed
# INF's raised by one, and names its folder for it; v11 passed the branch's
# installer version, which the writer now refuses as an argument, so
# MIN_BUILD_SCRIPT_VERSION is 12.
#
# v13: the signed Lumascope Classic driver package is committed, and every
# build, signed or not, carries it as committed after checking that its INF
# is the one its catalog was signed over; no build stamps or signs it any
# more, and only -SignClassicDriver needs Inf2Cat. A v12 copy would stamp an
# INF that no longer holds the placeholder (a signed build fails) or leave
# the driver out (an unsigned one), so MIN_BUILD_SCRIPT_VERSION is 13.
#
# v14: a signed build refuses a certificate that is not Etaluma's before it
# signs anything (-SignClassicDriver asks instead), and reads back every
# signature it makes, stopping on one Windows would not trust, and logs each
# file it verified; v13 checked only signtool's exit code, and its log held
# no line from signtool. A v13 copy still builds this branch correctly, so
# MIN_BUILD_SCRIPT_VERSION is unchanged.
#
# v15: each build's output folder is named for its version and the time it
# started, so no build writes into a folder an earlier one filled; v14 named
# it for the version alone and never emptied it, so a second build of one
# version left the first one's files beside its own. A v14 copy still builds
# this branch correctly, so MIN_BUILD_SCRIPT_VERSION is unchanged.
#
# v16: the MSI adds the Lumascope Classic driver with Windows' pnputil, and
# the setup bundle runs no driver step: the spec builds no one-file step, so
# no build signs or passes lvp_fx2_driver_step_setup.exe, and a signed build
# signs five files. A v15 copy stops on that exe not being built, so
# MIN_BUILD_SCRIPT_VERSION is 16.
#
# v17: -SignCommittedBinaries signs, in the branch's own clone, each Windows
# binary the branch commits into the app that does not already carry
# Etaluma's timestamped signature, and leaves them in exe_artifacts for
# commit. Smart App Control refuses an unsigned file only Etaluma ships,
# and -SignClassicDriver cannot carry them: it re-signs the driver's catalog
# with a new DriverVer every run. A v16 copy still builds this branch
# correctly, so MIN_BUILD_SCRIPT_VERSION is unchanged.
#
# v18: the build's Python is 3.12 or 3.13, whichever candidate offers it;
# v17 took any 3.12 or newer, so a box whose only Python is 3.14 (all
# python.org offers now) built the installer on 3.14 and said nothing.
# A v17 copy on such a box builds this branch on 3.14, so
# MIN_BUILD_SCRIPT_VERSION is 18.
#
# v19: each exe carries a Windows version resource naming the company, the
# product and the release (exe_version.json, written beside build_id.txt and
# read back from each exe after PyInstaller), and the MSI and the bundle are
# given the same company as their Manufacturer, which Package.wxs and
# Bundle.wxs no longer default. A v18 copy passes no Manufacturer and the
# MSI fails, so MIN_BUILD_SCRIPT_VERSION is 19.
#
# v20: the product name is spelled once, $product_installed, and handed to
# the spec in exe_version.json beside the company; Package.wxs and
# Bundle.wxs no longer default ProductName or the version, so a value the
# build failed to pass fails the MSI. A v19 copy hands the spec no product
# and the spec refuses it, so MIN_BUILD_SCRIPT_VERSION is 20.
#
# v21: -Engineering <Firmware ref>, or the question an interactive run asks,
# builds the installer with the engineering plugin inside. The script fetches
# Firmware at that ref, unpacks the plugin's wheel in a folder outside the
# venv, asks the branch's LumaViewPro whether it takes that plugin, and hands
# the spec the plugin's folder in window_build.json. Both installers are the
# Qt window; the spec decides that, so the script says nothing of it. A v20
# copy still builds this branch's customer installer correctly and refuses
# -Engineering as a parameter it does not know, so MIN_BUILD_SCRIPT_VERSION is
# unchanged.
#
# v22: a second program, the REST server with no window, ships in
# rest_server\. The script checks its version resource, signs it in a signed
# build, and starts it once (check_rest_server.py), refusing a build where it
# does not answer. A v21 copy ships it unsigned in a signed build and never
# started, so MIN_BUILD_SCRIPT_VERSION is 22.
$script_version = 22

$repo_url = "https://github.com/EtalumaSupport/LumaViewPro.git"
$plugin_repo_url = "https://github.com/EtalumaSupport/Firmware.git"
$script_dir = Split-Path -Parent $PSCommandPath
$config_file = Join-Path $script_dir ".build_config"

function Get-BuildPython {
    $probe = "import json, sys; print(json.dumps({'executable': sys.executable, 'version': [sys.version_info[0], sys.version_info[1], sys.version_info[2]]}))"
    $candidates = @(
        @{ Label = "py -3.13"; Command = "py"; Args = @("-3.13") }
        @{ Label = "py -3.12"; Command = "py"; Args = @("-3.12") }
        @{ Label = "python"; Command = "python"; Args = @() }
        @{ Label = "python3"; Command = "python3"; Args = @() }
    )

    foreach ($candidate in $candidates) {
        try {
            $result = & $candidate.Command @($candidate.Args + @("-c", $probe)) 2>$null
            if ($LASTEXITCODE -ne 0 -or -not $result) { continue }

            $info = $result | ConvertFrom-Json
            $major = [int]$info.version[0]
            $minor = [int]$info.version[1]
            $patch = [int]$info.version[2]

            if ($major -eq 3 -and $minor -ge 12 -and $minor -le 13) {
                return [PSCustomObject]@{
                    Label = $candidate.Label
                    Command = $candidate.Command
                    Args = $candidate.Args
                    Executable = $info.executable
                    Version = "$major.$minor.$patch"
                }
            }
        } catch {
            continue
        }
    }

    return $null
}

# The installer's four-part Major.Minor.Patch.Revision version, from
# version.txt's first line, for the Bundle's ProductVersion and the MSI's
# Version. Burn compares all four fields to tell an upgrade of the bundle:
# without a unique 4th component every beta gets version "4.0.0" and
# beta3 -> beta6 is invisible to it (related-bundle Detect doesn't fire).
# Windows Installer compares only the first three, so the MSI's MajorUpgrade
# carries AllowSameVersionUpgrades (Package.wxs) to remove the older beta
# itself.
# Encoding rules:
#
#   X.Y.Z-betaN     -> X.Y.Z.N    (beta number in revision slot)
#   X.Y.Z           -> X.Y.Z.99   (release > any beta in same series)
#   X.Y.Z-<other>   -> X.Y.Z.0    (dev/rc/etc -- lowest, never shipped)
#
# When the next major series (4.1.0) starts shipping, X.Y.Z.99 of the older
# series stays below 4.1.0.* automatically, so no transition logic needed.
function Get-InstallerVersion([string]$version) {
    if ($version -match '^(\d+\.\d+\.\d+)-beta(\d+)$') {
        return "$($matches[1]).$($matches[2])"
    } elseif ($version -match '^(\d+\.\d+\.\d+)$') {
        return "$($matches[1]).99"
    } elseif ($version -match '^(\d+\.\d+\.\d+)-') {
        return "$($matches[1]).0"
    }
    Write-Host "ERROR: Can't derive installer version from version.txt: $version"
    Exit 1
}

# ---------------------------------------------------------------------------
# Build directory selection
# ---------------------------------------------------------------------------
# Default to script location; user can override and it's saved for next time
$build_dir = $script_dir
if (Test-Path $config_file) {
    $saved = (Get-Content $config_file -TotalCount 1).Trim()
    if ($saved -and (Test-Path $saved)) { $build_dir = $saved }
}

Write-Host "`nBuild directory: $build_dir"
$change = Read-Host -Prompt "Update build directory? [y/N]"
if ($change -eq "y" -or $change -eq "Y") {
    $new_dir = Read-Host -Prompt "Build directory"
    if ($new_dir) {
        New-Item -Path $new_dir -ItemType Directory -Force | Out-Null
        $build_dir = (Resolve-Path $new_dir).Path
    }
}
# Save preference
Set-Content $config_file $build_dir

# The package type and the signing choice belong to a build: a signing
# mode builds nothing and asks neither. $BuildType is assigned only a value
# its ValidateSet accepts; an empty assignment to it throws.
if ($SignClassicDriver -and $SignCommittedBinaries) {
    Write-Host "ERROR: -SignClassicDriver and -SignCommittedBinaries are separate runs; give one."
    Exit 1
}
$signing_mode = $SignClassicDriver -or $SignCommittedBinaries
if ($Engineering -and $signing_mode) {
    Write-Host "ERROR: -Engineering makes a build and the signing modes make none; give one."
    Exit 1
}
$signing_file = Join-Path $script_dir "dependencies\signing\thumbprint.txt"
$sign_build = [bool]$Sign
if (-not $signing_mode) {
    $build_type_given = [bool]$BuildType
    if (-not $build_type_given) {
        Write-Host "`nPackage type:"
        Write-Host "  [1] Dev package (reuse cached build environment when possible)"
        Write-Host "  [2] Release package (recreate build environment from scratch)"
        $build_type_choice = Read-Host -Prompt "Select package type [1/2] (default 1)"

        switch ($build_type_choice) {
            "2" { $BuildType = "Release" }
            default { $BuildType = "Dev" }
        }
    }
    Write-Host "Package type: $BuildType"

    # Asked of an interactive run only, default the customer's: a run given
    # its package type on the command line makes the engineering build only
    # by -Engineering.
    if (-not $Engineering -and -not $build_type_given) {
        Write-Host "`nWhich build:"
        Write-Host "  [1] Customer (no plugin)"
        Write-Host "  [2] Engineering (the engineering plugin inside; not for customers)"
        $build_choice = Read-Host -Prompt "Select build [1/2] (default 1)"
        if ($build_choice -eq "2") {
            $Engineering = (Read-Host -Prompt "Firmware branch, tag or commit for the plugin (default 3.0-firmware)").Trim()
            if (-not $Engineering) { $Engineering = "3.0-firmware" }
        }
    }
    Write-Host "Build: $(if ($Engineering) {"Engineering, plugin from Firmware $Engineering"} else {'Customer'})"

    # Each signed build spends signatures from the certificate's monthly
    # allowance, so an interactive run asks, default no; a run given its
    # package type on the command line is signed only by -Sign.
    if (-not $sign_build -and -not $build_type_given -and (Test-Path $signing_file)) {
        $sign_choice = Read-Host -Prompt "Sign this build? [y/N]"
        $sign_build = $sign_choice -match '^(y|yes)$'
    }
    Write-Host "Signed build: $(if ($sign_build) {'yes'} else {'no'})"
}

# All build paths relative to build_dir
$tmp = Join-Path $build_dir "_tmp"
$artifacts = Join-Path $build_dir "exe_artifacts"
$deps = Join-Path $script_dir "dependencies"
$venv = Join-Path $build_dir "buildvenv"

# Make sure we're not stuck inside a previous build
Set-Location $build_dir

# ---------------------------------------------------------------------------
# Build log capture
# ---------------------------------------------------------------------------
# Tee every byte that follows (Write-Host, native command stdout/stderr,
# Python warnings, WiX output, exit codes) into a timestamped log file
# alongside the console echo. Bench evidence 2026-05-08: when beta6
# silently shipped a broken imagecodecs and the soak failed, post-mortem
# required operator-captured console output; now the capture happens
# automatically and the operator just attaches the file.
$build_log_ts = (Get-Date -Format 'yyyyMMdd_HHmmss')
if (-not (Test-Path $artifacts)) { New-Item -ItemType Directory -Path $artifacts -Force | Out-Null }
$build_log = Join-Path $artifacts "build_$build_log_ts.log"
# A transcript left recording in this PowerShell session -- by a copy of this
# script older than v11, or by anything else -- makes the next Start-Transcript
# silently write to nothing. Drain any stale transcript stack before opening
# this run's log.
while ($true) {
    try { Stop-Transcript -ErrorAction Stop | Out-Null }
    catch { break }
}
Start-Transcript -Path $build_log -IncludeInvocationHeader | Out-Null

# Everything from here to the end runs inside this try, left unindented, so
# its finally closes the transcript on every way out: each Exit, a terminating
# error, and Ctrl+C. An exit that skipped the close left the transcript
# recording whatever was typed next in the same window.
try {

function Write-Phase {
    param([string]$Name)
    Write-Host ""
    Write-Host "[$(Get-Date -Format 'HH:mm:ss')] === $Name ==="
}

Write-Host ""
Write-Host "================================================================"
Write-Host "  LumaViewPro build starting at $(Get-Date -Format 'yyyy-MM-dd HH:mm:ss')"
Write-Host "  Build host:   $env:COMPUTERNAME (user $env:USERNAME)"
Write-Host "  Script path:  $PSCommandPath"
Write-Host "  PowerShell:   $($PSVersionTable.PSVersion)"
Write-Host "  Branch param: '$Branch'"
Write-Host "  BuildType:    '$BuildType'"
Write-Host "  Engineering:  '$Engineering'"
Write-Host "  Build dir:    $build_dir"
Write-Host "  Log file:     $build_log"
Write-Host "================================================================"

# ---------------------------------------------------------------------------
# Select branch
# ---------------------------------------------------------------------------
if (-not $Branch) {
    # Built from the live remote, never hardcoded. The previous hardcoded
    # four offered 4.0.0-wave7-decomp and 4.1.0-dev, neither of which
    # exists on origin -- two of four entries failed at the clone.
    #
    # Ordering by recency needs commit DATES, and ls-remote cannot supply
    # them here: `git ls-remote --heads --sort=-committerdate` fatals with
    # "requires access to object data" outside a repo, and with "missing
    # object" inside an empty one. A blobless bare clone carries the
    # commits without any file contents -- measured 1.7 s / 3.5 MB against
    # this repo -- and is deleted again as soon as the list is read.
    $refcache = Join-Path $build_dir "_branchrefs.git"
    if (Test-Path $refcache) { Remove-Item $refcache -Recurse -Force }
    $ErrorActionPreference = "Continue"
    git clone --bare --filter=blob:none --no-tags -q $repo_url $refcache 2>&1 | Out-Null
    $refcache_exit = $LASTEXITCODE
    $ErrorActionPreference = "Stop"
    if ($refcache_exit -ne 0) {
        Write-Host "ERROR: could not read the branch list from $repo_url (git exit $refcache_exit)."
        Write-Host "  The build clones this same remote a few steps later, so this is"
        Write-Host "  almost certainly a network or credential problem that would stop"
        Write-Host "  the build anyway."
        Write-Host "  To skip the menu entirely:  .\build.ps1 -Branch <name>"
        Set-Location $build_dir
        Exit 1
    }

    # Release lines first so a release build is never buried under active
    # development, then the ten most recently updated branches. The release
    # pattern is derived rather than listed, so 4.0.1 / 4.1.0 age in with
    # no edit here; anything older or oddly named is still reachable by
    # typing it, or via -Branch.
    $release_pattern = '^[0-9]+\.[0-9]+\.[0-9]+(-beta[0-9]*)?$'
    $all_refs = @(& git --git-dir=$refcache for-each-ref --sort=-committerdate --format='%(refname:short)' refs/heads/)
    $releases = @($all_refs | Where-Object { $_ -match $release_pattern })
    $recent = @($all_refs | Where-Object { $releases -notcontains $_ } | Select-Object -First 10)
    $branches = @($releases) + @($recent)
    Remove-Item $refcache -Recurse -Force

    Write-Host "`nAvailable branches (releases first, then 10 most recent):"
    for ($i = 0; $i -lt $branches.Count; $i++) {
        Write-Host "  [$($i+1)] $($branches[$i])"
    }
    Write-Host "  [0] Enter custom branch"
    $choice = Read-Host -Prompt "Select branch (1-$($branches.Count), 0 for custom, or type a branch name directly)"
    if ($choice -eq "0" -or -not $choice) {
        $Branch = Read-Host -Prompt "Branch name"
    } elseif ($choice -match '^\d+$') {
        $idx = [int]$choice - 1
        if ($idx -ge 0 -and $idx -lt $branches.Count) {
            $Branch = $branches[$idx]
        } else {
            Write-Host "Invalid selection"
            Exit 1
        }
    } else {
        $Branch = $choice
    }
}
Write-Host "Building branch: $Branch"

# ---------------------------------------------------------------------------
# Find dependencies
# ---------------------------------------------------------------------------
if (-not (Test-Path $deps)) {
    New-Item $deps -ItemType Directory -Force | Out-Null
    Write-Host "`nCreated dependencies\ folder. See dependencies\README.md for what to put there."
}

# Basler's USB camera driver MSI. Required: the build lays Basler's driver
# package out of it (basler_usb_driver.py) and the installer adds that package
# with pnputil, so a build with none would ship an installer whose Basler
# cameras find no driver, and a build with two would ship whichever a folder
# listing names first. The signing modes build no installer and need none.
$pylon_msi = ""
$pylon_files = @(Get-ChildItem -Path $deps -File -Filter "*pylon*USB*.msi" -ErrorAction SilentlyContinue)
if (-not $signing_mode -and $pylon_files.Count -ne 1) {
    Write-Host ""
    Write-Host "ERROR: dependencies\ must hold exactly one Basler USB camera driver MSI (*pylon*USB*.msi); it holds $($pylon_files.Count)$(if ($pylon_files) {': ' + (($pylon_files | ForEach-Object { $_.Name }) -join ', ')})."
    Write-Host "Put the one driver MSI the installer is to carry there (see dependencies\README.md), and remove any other."
    Set-Location $build_dir
    Exit 1
}
if ($pylon_files) { $pylon_msi = $pylon_files[0].FullName; Write-Host "Found Basler USB driver MSI: $pylon_msi" }

# ---------------------------------------------------------------------------
# Optional dependencies — bundle uses them when present, skips silently when
# absent. Drop the matching files into dependencies\ to enable.
# ---------------------------------------------------------------------------

# IDS Peak runtime (USB3 transport layer for IDS cameras). InstallShield
# .exe — needs a recorded setup.iss for silent install. See
# BUILD_INSTRUCTIONS.md > Optional Dependencies.
#
# IDS ships TWO executables and only one of them can be driven silently.
# The DOWNLOAD is a package named "ids-peak-win-<variant>-setup-64-<ver>"
# (hyphens); the actual installer lives INSIDE it as
# "ids_peak_<ver>.exe" (underscores). Per the IDS peak 26.06 readme:
# "The required silent setup command line parameters can only be
# processed by the ids_peak_<version>.exe."
#
# So the underscore spelling is not an accident to be widened away -- it
# is what distinguishes the driveable installer from the wrapper. Bundling
# the wrapper yields an ExePackage that rejects /s /f1 at install time
# (observed 2026-08-17: exit 0x80042000, twice). The near-miss guard below
# catches the wrapper by name and says so.
$IDS_EXE_PATTERN = '(?i)^ids_peak_.*\.exe$'
$IDS_WRAPPER_PATTERN = '(?i)^ids[- ]peak[- ].*\.exe$'
$ids_peak_exe = ""
$ids_peak_iss = ""
$ids_files = @(Get-ChildItem -Path $deps -File -ErrorAction SilentlyContinue |
               Where-Object { $_.Name -match $IDS_EXE_PATTERN })
if ($ids_files) {
    $ids_iss_files = Get-ChildItem -Path $deps -Filter "setup.iss" -ErrorAction SilentlyContinue
    if ($ids_iss_files) {
        $ids_peak_exe = $ids_files[0].FullName
        $ids_peak_iss = $ids_iss_files[0].FullName
        Write-Host "Found IDS Peak: $ids_peak_exe"
        Write-Host "Found IDS Peak setup.iss: $ids_peak_iss"
    } else {
        Write-Host "Found IDS Peak EXE but no setup.iss in dependencies\ - IDS Peak will NOT be bundled (silent install needs both)"
    }
}

# The FX2's driver package (LS460/LS560/LS620/LS720) is not a dependency here:
# the signed INF and catalog are in the repo (build_exe\fx2_driver\), checked
# and carried by every build. Its libusb library is the driver's own
# (src\_lumascope\drivers\libusb_windows\), with the firmware hex, through
# the release spec, which refuses a build without either.
$fx2_dir = Join-Path $deps "fx2"

# VC++ Redistributable (x64). REQUIRED for the bundle: the app no longer
# ships msvcp140/concrt140 app-local (a stale bundled copy shadowed the
# system runtime and broke the IDS SDK's DLL init on client machines), so
# the installer must guarantee the system runtime exists on machines
# where LVP is the first thing installed. Download vc_redist.x64.exe
# from Microsoft and drop it in dependencies\. See BUILD_INSTRUCTIONS.md.
$vc_redist_exe = ""
$vc_redist_files = Get-ChildItem -Path $deps -Filter "vc_redist.x64.exe" -ErrorAction SilentlyContinue
if ($vc_redist_files) {
    $vc_redist_exe = $vc_redist_files[0].FullName
    Write-Host "Found VC++ Redistributable: $vc_redist_exe ($((Get-Item $vc_redist_exe).VersionInfo.FileVersion))"
}

# Near-miss guard. Absence of an optional dependency is LEGAL -- most builds
# ship without IDS or FX2 on purpose. What is not legal is a file that was
# clearly placed here to be bundled and silently was not, which is what a
# selector mismatch produces: the build reports success and the installer
# carries no driver. The cost of detecting the one occurrence of this was a
# bench trip plus log forensics, so it fails the build here instead.
#
# Each entry is (what was actually selected, a deliberately loose matcher for
# "a human meant this", the message). Loose matchers anchor on the real
# extension so .bak / .zip parking copies are ignored.
$near_misses = @()

if (-not $ids_files) {
    foreach ($f in @(Get-ChildItem -Path $deps -File -ErrorAction SilentlyContinue |
                     Where-Object { $_.Name -match $IDS_WRAPPER_PATTERN })) {
        $near_misses += "dependencies\$($f.Name) is the IDS DOWNLOAD PACKAGE, not the installer. Extract it and use the inner ids_peak_<version>.exe -- only that one accepts /s /f1 (the wrapper exits 0x80042000)"
    }
    foreach ($f in @(Get-ChildItem -Path $deps -File -ErrorAction SilentlyContinue |
                     Where-Object { $_.Name -match '(?i)ids.*peak.*\.exe$' -and
                                    $_.Name -notmatch $IDS_WRAPPER_PATTERN })) {
        $near_misses += "dependencies\$($f.Name) looks like an IDS Peak installer but did not match the selector $IDS_EXE_PATTERN"
    }
}
if ($ids_files -and -not $ids_peak_iss) {
    $iss_lookalikes = @(Get-ChildItem -Path $deps -File -ErrorAction SilentlyContinue |
                        Where-Object { $_.Name -match '(?i)\.iss$' -and $_.Name -ne 'setup.iss' })
    foreach ($f in $iss_lookalikes) {
        $near_misses += "dependencies\$($f.Name) is a response file but the IDS silent install requires it to be named exactly 'setup.iss'"
    }
}
# An INF in either place was the old route and is now read by nothing:
# the build carries the repo's signed INF and catalog.
foreach ($f in @(Get-ChildItem -Path @($deps, $fx2_dir) -File -ErrorAction SilentlyContinue |
                 Where-Object { $_.Name -match '(?i)\.inf$' })) {
    $near_misses += "$($f.FullName) is no longer bundled: the FX2's INF ships from the repo (scripts\appBuild\build_exe\fx2_driver\). Remove the file"
}
# A libusb DLL in either place was the old route and is now read by nothing:
# the build takes the library from the driver's libusb_windows folder.
foreach ($f in @(Get-ChildItem -Path @($deps, $fx2_dir) -File -ErrorAction SilentlyContinue |
                 Where-Object { $_.Name -match '(?i)^libusb.*\.dll$' })) {
    $near_misses += "$($f.FullName) is no longer bundled: the FX2's libusb comes from the repo (src\_lumascope\drivers\libusb_windows\). Remove the file"
}

if ($near_misses.Count -gt 0) {
    Write-Host ""
    Write-Host "ERROR: dependencies\ contains file(s) that were meant to be bundled but were not:"
    $near_misses | ForEach-Object { Write-Host "  $_" }
    Write-Host ""
    Write-Host "Rename to match, or move the file out of dependencies\ if the omission is deliberate."
    Write-Host "Refusing to build an installer that silently lacks a driver someone tried to add."
    Set-Location $build_dir
    Exit 1
}

if (-not $vc_redist_exe) { Write-Host "No vc_redist.x64.exe in dependencies\ - bundle will NOT be built (the app does not ship msvcp140; the installer must chain the redistributable)" }
if (-not $ids_peak_exe) { Write-Host "No IDS Peak runtime in dependencies\ - IDS cameras will need manual driver install on customer machines" }

# ---------------------------------------------------------------------------
# Check tools
# ---------------------------------------------------------------------------
Write-Host "`nChecking tools..."
try { $wix_version_raw = & wix --version 2>&1; Write-Host "  WiX: $wix_version_raw" } catch { Write-Host "ERROR: WiX not found. Run: dotnet tool install --global wix --version 6.0.0"; Exit 1 }

# Require WiX v6.x. Bundle.wxs is authored for the v4-v6
# WixToolset.Bal.wixext API. v7 restructured WixStdBA and added a required
# scope field in the Burn-BA plan protocol; bundles built with v7 still
# produce a -setup.exe but fail at customer install with 0x80070057 "Failed
# to read plan scope of BAEnginePlan args". Catch the wrong WiX up front,
# before the build wastes 5+ minutes producing a broken bundle.
#
# Written as an allowlist rather than a refusal of v7, because a refusal has
# to enumerate every way it can be fooled. `wix --version` goes through
# Out-String first: with 2>&1 it can arrive as an ARRAY, and -match against
# an array does not populate $Matches -- so a version test reading
# $matches[1] silently picks up whatever the branch menu above left there,
# and [int]$null is 0, which passes a "-ge 7" test. Array, empty, null and
# unparseable inputs now land in the same refusal as v5 and v7.
$wix_version_text = ($wix_version_raw | Out-String).Trim()
if ($wix_version_text -notmatch '^6\.') {
    Write-Host ""
    Write-Host "ERROR: WiX version '$wix_version_text' is not supported by this build."
    Write-Host "  This build's Bundle.wxs requires WiX v6.x."
    Write-Host "  Downgrade with:"
    Write-Host "    dotnet tool uninstall --global wix"
    Write-Host "    dotnet tool install --global wix --version 6.0.0"
    Write-Host "    wix extension remove --global WixToolset.Bal.wixext"
    Write-Host "  See scripts\appBuild\BUILD_INSTRUCTIONS.md for details."
    Exit 1
}

try { $v = & git --version 2>&1; Write-Host "  Git: $v" } catch { Write-Host "ERROR: Git not found"; Exit 1 }

$python = Get-BuildPython
if (-not $python) {
    Write-Host "ERROR: Python 3.12 or 3.13 not found. The installer is built on 3.13; 3.14 is not yet a build Python, and the signing modes need it too. Install Python 3.13 and make sure it is available via py, python, or python3."
    Exit 1
}
Write-Host "  Build Python: $($python.Version) [$($python.Executable)]"
$wix_exe = (Get-Command wix).Source

# ---------------------------------------------------------------------------
# Code signing (when asked)
# ---------------------------------------------------------------------------
# A certificate is configured by its SHA-1 thumbprint in
# dependencies\signing\thumbprint.txt; the certificate and its key are in the
# build account's certificate store, where the CA's cloud signing tool puts
# them. The file is read only for a signed run (-Sign, the yes above,
# -SignClassicDriver or -SignCommittedBinaries): a configured box still
# builds unsigned unless asked.
# A signed build signs every file Windows checks the publisher of; every build,
# signed or not, carries the Lumascope Classic driver as committed, its
# catalog signed once by -SignClassicDriver, so no build requires the
# certificate. Only -SignClassicDriver makes a catalog, so only it needs
# Inf2Cat.
$signing_thumbprint = ""
$signtool = ""
$inf2cat = ""
$timestamp_url = "http://timestamp.digicert.com"
# The publisher Windows shows for every file a build signs: the name on
# Etaluma's certificate.
$publisher_name = "Etaluma, Inc."
$signing_name = ""
$signed_count = 0
if ($sign_build -or $signing_mode) {
    if (-not (Test-Path $signing_file)) {
        Write-Host "ERROR: signing was asked for and dependencies\signing\thumbprint.txt is not there. Put the certificate's thumbprint in it, or build unsigned."
        Exit 1
    }
    $signing_thumbprint = ([System.IO.File]::ReadAllText($signing_file) -replace '\s', '').ToUpper()
    $signing_cert = Get-ChildItem Cert:\CurrentUser\My, Cert:\LocalMachine\My -ErrorAction SilentlyContinue |
        Where-Object { $_.Thumbprint -eq $signing_thumbprint -and $_.HasPrivateKey } | Select-Object -First 1
    if (-not $signing_cert) {
        Write-Host "ERROR: dependencies\signing\thumbprint.txt names $signing_thumbprint, and no certificate with that thumbprint and its key is in CurrentUser\My or LocalMachine\My. Sign in to the CA's signing tool, or build unsigned."
        Exit 1
    }
    # A certificate trusted on this box alone (a test certificate) signs
    # files every other PC shows as "Unknown publisher", so a build stops on
    # one before spending a signature. -SignClassicDriver may sign a test
    # pair on purpose, so it asks.
    $signing_name = $signing_cert.GetNameInfo([System.Security.Cryptography.X509Certificates.X509NameType]::SimpleName, $false)
    if ($signing_name -ne $publisher_name) {
        if (-not $SignClassicDriver) {
            Write-Host "ERROR: dependencies\signing\thumbprint.txt names a certificate issued to '$signing_name', not '$publisher_name'. Put Etaluma's thumbprint in it, or build unsigned."
            Exit 1
        }
        $sign_anyway = Read-Host -Prompt "The certificate is issued to '$signing_name', not '$publisher_name'. Sign the Classic driver with it? [y/N]"
        if ($sign_anyway -notmatch '^(y|yes)$') { Write-Host "Not signed: the certificate is not $publisher_name's."; Exit 1 }
    }
    # Newest SDK and Driver Kit first: their version folders sort by name.
    $kits = Join-Path ${env:ProgramFiles(x86)} "Windows Kits\10\bin"
    $signtool = (Get-ChildItem $kits -Recurse -Filter signtool.exe -ErrorAction SilentlyContinue |
        Where-Object { $_.FullName -like '*\x64\*' } | Sort-Object FullName -Descending | Select-Object -First 1).FullName
    $inf2cat = (Get-ChildItem $kits -Recurse -Filter Inf2Cat.exe -ErrorAction SilentlyContinue |
        Sort-Object FullName -Descending | Select-Object -First 1).FullName
    if (-not $signtool) { Write-Host "ERROR: signing was asked for and signtool.exe is not under $kits. Install the Windows SDK (its Signing Tools)."; Exit 1 }
    if ($SignClassicDriver -and -not $inf2cat) { Write-Host "ERROR: -SignClassicDriver needs Inf2Cat.exe, and it is not under $kits. Install the Windows Driver Kit."; Exit 1 }
    Write-Host "  Signing: $($signing_cert.Subject) ($signing_thumbprint)"
    Write-Host "  signtool: $signtool"
    if ($SignClassicDriver) { Write-Host "  Inf2Cat: $inf2cat" }
} else {
    Write-Host "  Signing: not asked for - unsigned build"
}

# A configured certificate that fails to sign a file stops the build: an
# installer half signed is worse than one plainly unsigned. Each signature
# is then read back as Windows reads it on a customer's PC: a chain this
# box trusts, the configured certificate, and a timestamp, without which the
# signature lapses when the certificate's year ends. The transcript records
# no output of signtool's, so the verified file is written to it here.
function Invoke-Sign([string]$path) {
    & $signtool sign /sha1 $signing_thumbprint /fd sha256 /tr $timestamp_url /td sha256 $path
    if ($LASTEXITCODE -ne 0) {
        Write-Host "ERROR: signing $path failed (signtool exit $LASTEXITCODE)"
        Set-Location $build_dir
        Exit 1
    }
    $signature = Get-AuthenticodeSignature -FilePath $path
    if ($signature.Status -ne 'Valid' -or $signature.SignerCertificate.Thumbprint -ne $signing_thumbprint -or -not $signature.TimeStamperCertificate) {
        Write-Host "ERROR: $path did not verify after signing: $($signature.Status) ($($signature.StatusMessage)); signer $($signature.SignerCertificate.Subject); timestamp $(if ($signature.TimeStamperCertificate) {'present'} else {'none'})"
        Set-Location $build_dir
        Exit 1
    }
    $script:signed_count += 1
    Write-Host "  Signed and verified: $path ($signing_name, timestamped)"
}

# ---------------------------------------------------------------------------
# Clean previous temp, clone fresh
# ---------------------------------------------------------------------------
if (Test-Path $tmp) { Remove-Item $tmp -Recurse -Force }
New-Item $tmp -ItemType Directory -Force | Out-Null

Write-Host "`nCloning $Branch..."
$clone = Join-Path $tmp "src"
$ErrorActionPreference = "Continue"
git clone --depth 1 --branch $Branch $repo_url $clone
$clone_exit = $LASTEXITCODE
$ErrorActionPreference = "Stop"
if ($clone_exit -ne 0) { Write-Host "ERROR: Clone failed"; Exit 1 }

# Capture HEAD SHA before .git is wiped; useful for tying a released
# installer back to a specific commit when the post-mortem starts from
# the bundle exe rather than the build log.
$ErrorActionPreference = "Continue"
$git_sha = (& git -C $clone rev-parse HEAD 2>$null).Trim()
$ErrorActionPreference = "Stop"
$git_sha_short = if ($git_sha) { $git_sha.Substring(0, 7) } else { '<unknown>' }
Write-Host "Git SHA: $git_sha ($git_sha_short)"

# This script is copied to the build box by hand while every other build
# input comes from the clone, so it is the one input that can silently be
# older than the branch it is building. Checked here because the clone is
# what declares the requirement, and this is the first point it exists --
# roughly five seconds in, before venv, pip, PyInstaller and WiX.
$min_file = Join-Path $clone "scripts\appBuild\MIN_BUILD_SCRIPT_VERSION"
if (Test-Path $min_file) {
    # Out-String normalises the String-vs-Object[] return that has defeated
    # version guards in this file before; the BOM strip handles a one-line
    # text file edited on Windows. Anchored both ends, compared as integers.
    $min_raw = ((Get-Content $min_file -TotalCount 1 | Out-String) -replace "`u{FEFF}", '').Trim()
    if ($min_raw -notmatch '^\d+$') {
        Write-Host ""
        Write-Host "ERROR: MIN_BUILD_SCRIPT_VERSION is unreadable ('$min_raw')."
        Write-Host "  Refusing to build rather than assume this copy is current."
        Exit 1
    }
    $min_version = [int]$min_raw
    if ($script_version -lt $min_version) {
        Write-Host ""
        Write-Host "ERROR: your build.ps1 is v$script_version; this branch requires v$min_version."
        Write-Host "  Copy scripts\appBuild\build.ps1 from the latest LVP and re-run."
        Exit 1
    }
    Write-Host "Build script: v$script_version (branch requires v$min_version)"
} else {
    Write-Host "Build script: v$script_version (this branch declares no minimum)"
}

# The engineering plugin's source, from the private Firmware repository at the
# ref asked for. Fetched here, seconds in, so a build PC that cannot read the
# repository or a ref that is not there stops the run before the venv,
# PyInstaller and WiX. A fetch, not clone --branch, which takes no commit.
$plugin_source = Join-Path $tmp "firmware"
$plugin_sha = ""
if ($Engineering) {
    Write-Host "`nFetching the engineering plugin from Firmware at $Engineering..."
    $ErrorActionPreference = "Continue"
    git init -q $plugin_source
    git -C $plugin_source fetch --depth 1 $plugin_repo_url $Engineering
    $fetch_exit = $LASTEXITCODE
    if ($fetch_exit -eq 0) {
        git -C $plugin_source -c advice.detachedHead=false checkout -q FETCH_HEAD
        $fetch_exit = $LASTEXITCODE
    }
    $ErrorActionPreference = "Stop"
    if ($fetch_exit -ne 0) {
        Write-Host "ERROR: could not fetch '$Engineering' from $plugin_repo_url (git exit $fetch_exit)."
        Write-Host "  The repository is private: this PC's git needs a GitHub login that can read it."
        Write-Host "  If it can, the branch, tag or full commit hash '$Engineering' is not there."
        Set-Location $build_dir
        Exit 1
    }
    $plugin_sha = (& git -C $plugin_source rev-parse HEAD).Trim()
    Write-Host "Firmware SHA: $plugin_sha"
}

Remove-Item "$clone\.git*" -Recurse -Force -ErrorAction SilentlyContinue

# The installed banner names its commit through LVP's one reader, which reads
# .git_archival.txt beside the bundled code. Written after the .git* removal
# above, which would take it too, and with no byte-order mark (see v3). An
# installer that cannot name its commit is refused, not shipped.
if (-not $git_sha) {
    Write-Host "ERROR: the clone's commit could not be read; an installer must name the commit it was built from."
    Exit 1
}
[System.IO.File]::WriteAllText((Join-Path $clone ".git_archival.txt"), "node: $git_sha`n", (New-Object System.Text.UTF8Encoding $false))

# ---------------------------------------------------------------------------
# Read version
# ---------------------------------------------------------------------------
$ver_raw = (Get-Content "$clone\version.txt" -TotalCount 1).Trim()
if ($ver_raw -match '^\S+') { $version = $matches[0] } else { Write-Host "ERROR: Can't parse version.txt"; Exit 1 }

# ---------------------------------------------------------------------------
# -SignClassicDriver: the Lumascope Classic driver package signed for commit
# ---------------------------------------------------------------------------
# Run when the INF changes. The package is signed in this run's own clone,
# which the next run deletes, so a failed signature leaves nothing behind:
# the INF's DriverVer is written with today's date and the driver's own
# version (the committed INF's with its last part raised by one), whatever
# the app's version, its catalog is made and signed with a timestamp, which
# keeps it valid after the certificate's year ends, and the pair is verified.
# Only a verified pair is copied out, the catalog named as the INF's
# CatalogFile names it (Inf2Cat writes the name in lower case), into its own
# folder under exe_artifacts, for commit.
if ($SignClassicDriver) {
    Write-Phase "Lumascope Classic driver package"
    $fx2_package_dir = Join-Path $clone "scripts\appBuild\build_exe\fx2_driver"
    $fx2_package_inf = Join-Path $fx2_package_dir "Lumascope_Classic.inf"
    $fx2_package_cat = Join-Path $fx2_package_dir "Lumascope_Classic.cat"
    $fx2_driver_ver = & $python.Command @($python.Args + @(
        (Join-Path $clone "scripts\appBuild\config\fx2_driver_package.py"), "sign", $fx2_package_inf))
    if ($LASTEXITCODE -ne 0) { Write-Host "ERROR: the Classic driver's DriverVer was not written"; Exit 1 }
    Write-Host "  DriverVer: $fx2_driver_ver"
    $fx2_driver_version = ($fx2_driver_ver -split ',')[1]
    & $inf2cat "/driver:$fx2_package_dir" "/os:10_X64"
    if ($LASTEXITCODE -ne 0) { Write-Host "ERROR: Inf2Cat could not make the Classic driver's catalog (exit $LASTEXITCODE)"; Exit 1 }
    Invoke-Sign $fx2_package_cat
    # The signer's chain and the timestamp, which no check off Windows can
    # read: the catalog holds the INF's hashes signed or not.
    & $signtool verify /pa /tw /hash SHA256 /c $fx2_package_cat $fx2_package_inf
    if ($LASTEXITCODE -ne 0) { Write-Host "ERROR: the signed Classic driver package did not verify (signtool exit $LASTEXITCODE)"; Exit 1 }
    $fx2_package_out = Join-Path $artifacts "classic_driver_$($fx2_driver_version)_$build_log_ts"
    New-Item $fx2_package_out -ItemType Directory -Force | Out-Null
    Copy-Item $fx2_package_inf -Destination (Join-Path $fx2_package_out "Lumascope_Classic.inf")
    Copy-Item $fx2_package_cat -Destination (Join-Path $fx2_package_out "Lumascope_Classic.cat")
    Write-Host "Signed and verified: commit Lumascope_Classic.inf and Lumascope_Classic.cat from $fx2_package_out"
    Copy-Item $build_log -Destination (Join-Path $fx2_package_out "sign.log") -Force
    Exit 0
}

# ---------------------------------------------------------------------------
# -SignCommittedBinaries: the Windows binaries the branch commits, signed
# ---------------------------------------------------------------------------
# Run when a binary is committed or rebuilt (the Classic's libusb). Smart App
# Control refuses to load an unsigned file the cloud has never seen, and a
# binary only Etaluma ships is always one, so each ships with Etaluma's
# signature and a timestamp, which keeps it valid after the certificate's
# year ends. committed_binaries.py finds them by their header under the
# clone's src\, the folder laid out at the install's root. Each is signed in
# this run's own clone, which the next run deletes; one already carrying
# Etaluma's timestamped signature is not signed again, since each signature
# spends the certificate's monthly allowance. Only verified files are copied
# out, each at its path under src\, into their own folder under
# exe_artifacts, for commit.
if ($SignCommittedBinaries) {
    Write-Phase "Committed Windows binaries"
    $committed = @(& $python.Command @($python.Args + @(
        (Join-Path $clone "scripts\appBuild\config\committed_binaries.py"), $clone)))
    if ($LASTEXITCODE -ne 0) { Write-Host "ERROR: the committed Windows binaries could not be listed"; Exit 1 }
    if ($committed.Count -eq 0) { Write-Host "No Windows binary is committed under src\: nothing to sign."; Exit 0 }
    $binaries_out = Join-Path $artifacts "committed_binaries_$build_log_ts"
    $binaries_signed = 0
    foreach ($relative in $committed) {
        $binary = Join-Path $clone "src\$($relative -replace '/', '\')"
        $signature = Get-AuthenticodeSignature -FilePath $binary
        $signer = if ($signature.SignerCertificate) {
            $signature.SignerCertificate.GetNameInfo([System.Security.Cryptography.X509Certificates.X509NameType]::SimpleName, $false)
        } else { '' }
        if ($signature.Status -eq 'Valid' -and $signer -eq $publisher_name -and $signature.TimeStamperCertificate) {
            Write-Host "  Already signed by $publisher_name, timestamped: src\$relative"
            continue
        }
        Invoke-Sign $binary
        $binary_out = Join-Path $binaries_out "src\$($relative -replace '/', '\')"
        New-Item (Split-Path -Parent $binary_out) -ItemType Directory -Force | Out-Null
        Copy-Item $binary -Destination $binary_out
        $binaries_signed += 1
    }
    if ($binaries_signed -eq 0) { Write-Host "Every committed Windows binary is already signed: nothing to commit."; Exit 0 }
    Write-Host "Signed and verified: commit the $binaries_signed file(s) under $binaries_out\src\ at the same paths under src\"
    Copy-Item $build_log -Destination (Join-Path $binaries_out "sign.log") -Force
    Exit 0
}

# Stamp a real BUILD identity. version.txt lines 2-3 are written by the
# pre-commit hook and identify a COMMIT (line 3's "GUID" is random per
# commit, not per build), so every rebuild of one SHA produced banners
# that were byte-identical -- three builds of f17cac2a on 2026-08-17 all
# reported the same GUID, and the only way to tell them apart was an
# install-log timestamp. That is exactly the case that arises when build
# INPUTS change while source does not, which is when it matters most.
#
# It lands in its OWN file. version.txt is authored by exactly one writer
# -- the pre-commit hook -- because its line 1 is load-bearing far beyond
# the banner: it names the user's Documents data folder and is stamped
# into the TIFF Software tag of every saved image. The build ID is a
# diagnostic. Mixing the two is what let a PowerShell encoding default
# take out image capture in 4.0.0-beta29; see $script_version v3 above.
#
# WriteAllLines, not Set-Content: on Windows PowerShell 5.1
# `-Encoding UTF8` emits a byte-order mark and `utf8NoBOM` does not exist
# (PS 6+ only, so it would fail parameter validation on the build host).
# The .NET default here is UTF-8 without a BOM on every PowerShell.
#
# UTC start + build host: deterministic, sorts, no RNG, and it survives
# into the installed exe because the spec bundles the file.
# Collision needs two builds started in the same second on one host;
# a build takes minutes, so that is left unguarded on purpose.
$build_id = "{0}-{1}" -f (Get-Date).ToUniversalTime().ToString("yyyyMMddTHHmmssZ"), $env:COMPUTERNAME
$build_id_file = Join-Path $clone "build_id.txt"
[System.IO.File]::WriteAllLines($build_id_file, [string[]]@($build_id))

# Fail the BUILD rather than ship an exe that cannot say what it is.
# beta29 reached a bench because a corrupt build identity was only
# detectable at first image capture, on the customer's machine.
$stamped = if (Test-Path $build_id_file) { (Get-Content $build_id_file -TotalCount 1).Trim() } else { "" }
if ($stamped -cnotmatch '^[\x20-\x7E]+$') {
    Write-Host ""
    Write-Host "ERROR: build_id.txt is missing or not 7-bit ASCII ('$stamped')."
    Write-Host "  Refusing to build rather than ship an exe with a corrupt build identity."
    Exit 1
}
Write-Host "Build ID: $build_id"

$product_installed = "LumaViewPro"
$product = if ($Engineering) { "$product_installed-Engineering-$version" } else { "$product_installed-$version" }

# Two names, because they answer different questions.
#
# $product identifies an ARTIFACT and carries the version, and says when it is
# the engineering build, so neither is taken for the other: the output
# folder (with the build's start time), the .msi and the -setup.exe. Two
# builds must never overwrite each other on disk, and a returned installer has to be attributable to
# the build that produced it.
#
# $product_installed identifies the INSTALLED PRODUCT and must never
# carry the version. Windows Installer reference-counts components by
# GUID and requires each GUID to own the same resource at the same path
# for the life of the product. Feeding a version-bearing name to
# ProductName made the install folder, Start Menu folder and both
# shortcut filenames change every release while their component GUIDs
# stayed fixed -- so on upgrade the component was still referenced by
# the incoming build, Windows Installer correctly declined to remove it,
# and the previous release's differently-named shortcut was left behind
# pointing at a deleted target. A stable name is what makes the
# component contract satisfiable at all.
#
# The version stays visible where it belongs: Add/Remove Programs (from
# ProductVersion), the app's own banner, version.txt, and support
# bundles.

# The per-build output folder, established here rather than at the MSI step
# because the diagnostics written during PyInstaller belong in it too. It
# holds one build's complete record -- installer, bundle, log, PyInstaller
# warn file and TOC manifests -- and is named for the time the build started,
# the same stamp as its log, so no other build writes into it: the log and
# manifests describe the installer sitting beside them, and every earlier
# build's folder is kept as it was.
$output_dir = Join-Path $artifacts "$($product)_$build_log_ts"
New-Item $output_dir -ItemType Directory -Force | Out-Null

$wix_ver = Get-InstallerVersion $version
Write-Host "Installer version (4-part): $wix_ver"

# Each exe's version resource, handed to the spec beside build_id.txt: the
# company Windows shows (the certificate's name, the MSI's and the bundle's
# Manufacturer), the installed product's name (the MSI's and the bundle's
# ProductName), the release and its four parts (exe_version_info.py).
$exe_version_file = Join-Path $clone "exe_version.json"
$exe_version = [ordered]@{ company = $publisher_name; product = $product_installed; version = $version; file_version = $wix_ver }
[System.IO.File]::WriteAllText($exe_version_file, ($exe_version | ConvertTo-Json))

Write-Host "`n======================================="
Write-Host "  Building $product"
Write-Host "  Installer version: $wix_ver"
Write-Host "======================================="

# Rename source dir
$src = Join-Path $tmp $product
Rename-Item $clone $product

# ---------------------------------------------------------------------------
# Create build venv and install dependencies
# ---------------------------------------------------------------------------
Write-Phase "Build Environment"

# What the venv is built from. A branch older than requirements-build.txt
# pins PyInstaller in its dev file, so it is built from that, as it always was.
if (Test-Path "$src\requirements-build.txt") {
    $requirements_file = "$src\requirements-build.txt"
} elseif (Test-Path "$src\requirements-dev.txt") {
    $requirements_file = "$src\requirements-dev.txt"
    Write-Host "This branch has no requirements-build.txt; installing its requirements-dev.txt, as builds of it always have."
} else {
    Write-Host "ERROR: this branch has neither requirements-build.txt nor requirements-dev.txt, so nothing pins PyInstaller."
    Set-Location $build_dir
    Exit 1
}

# A cached venv is reused only if it was built from these requirements:
# pip install -r adds and changes packages but never removes one, so a venv
# kept across a requirements change keeps everything the old ones installed.
# The stamp names every requirements*.txt at the branch root, not only the
# files the install reads, because following -r lines here would be a second
# requirements parser; the cost is a rebuild when only the dev file changes.
$stamp_file = Join-Path $venv "lvp_requirements.stamp"
$stamp_lines = @("python $($python.Version) $($python.Executable)")
foreach ($req in Get-ChildItem "$src\requirements*.txt" | Sort-Object Name) {
    $stamp_lines += "$($req.Name) $((Get-FileHash $req.FullName -Algorithm SHA256).Hash)"
}
$stamp = $stamp_lines -join "`n"

$venv_python = Join-Path $venv "Scripts\python.exe"
$recreate_reason = if ($BuildType -eq "Release") {
    "release build"
} elseif (-not (Test-Path $venv_python)) {
    "no cached environment"
} elseif (-not (Test-Path $stamp_file)) {
    "the cached environment records no requirements"
} elseif ([System.IO.File]::ReadAllText($stamp_file) -ne $stamp) {
    "this branch's requirements differ from the cached environment's"
} else {
    $null
}

if ($recreate_reason) {
    if (Test-Path $venv) {
        Write-Host "Removing cached build environment..."
        Remove-Item $venv -Recurse -Force
    }
    Write-Host "Creating build venv: $recreate_reason"
    & $python.Command @($python.Args + @("-m", "venv", $venv))
    if ($LASTEXITCODE -ne 0) { Write-Host "ERROR: Failed to create venv"; Exit 1 }
} else {
    Write-Host "Reusing cached build environment, built from these requirements: $venv"
}

Write-Host "Upgrading pip..."
& $venv_python -m pip install --upgrade pip --quiet
if ($LASTEXITCODE -ne 0) { Write-Host "ERROR: Failed to upgrade pip in build venv"; Set-Location $build_dir; Exit 1 }

Write-Host "Installing build dependencies from $(Split-Path -Leaf $requirements_file)..."
& $venv_python -m pip install -r $requirements_file
if ($LASTEXITCODE -ne 0) { Write-Host "ERROR: pip install failed"; Set-Location $build_dir; Exit 1 }

# Verify PyInstaller is available
& $venv_python -m PyInstaller --version
if ($LASTEXITCODE -ne 0) { Write-Host "ERROR: PyInstaller not available in build venv"; Set-Location $build_dir; Exit 1 }

# The packing environment, versions included: the TOC manifests name the
# files that shipped, and this is the one record of which release of each
# package they came from. Its own file in the output folder, because the
# transcript does not reliably hold a native program's output.
$freeze = & $venv_python -m pip freeze
if ($LASTEXITCODE -ne 0) { Write-Host "ERROR: pip freeze failed"; Set-Location $build_dir; Exit 1 }
$freeze_file = Join-Path $output_dir "pip_freeze_${version}_$build_log_ts.txt"
[System.IO.File]::WriteAllLines($freeze_file, [string[]]$freeze)
Write-Host "Build environment packages ($freeze_file):"
$freeze | ForEach-Object { Write-Host $_ }

# Written last, once the environment is complete and recorded, so an install
# that failed part-way is never taken for a finished one by the next build.
[System.IO.File]::WriteAllText($stamp_file, $stamp)

# ---------------------------------------------------------------------------
# The engineering plugin
# ---------------------------------------------------------------------------
# Unpacked into its own folder, never installed into the venv: that venv is
# kept for the next build, which may be a customer's. The spec puts the
# folder on its path only when window_build.json names it (window_build.py).
$plugin_version = ""
if ($Engineering) {
    Write-Phase "Engineering plugin"
    $plugin_wheels = Join-Path $tmp "plugin_wheel"
    $plugin_folder = Join-Path $tmp "plugin"
    & $venv_python -m pip wheel --no-deps --wheel-dir $plugin_wheels (Join-Path $plugin_source "etaluma-engineering")
    if ($LASTEXITCODE -ne 0) { Write-Host "ERROR: the engineering plugin's wheel did not build"; Set-Location $build_dir; Exit 1 }
    $plugin_wheel = (Get-ChildItem -Path $plugin_wheels -Filter "*.whl" | Select-Object -First 1).FullName
    & $venv_python -m pip install --no-deps --target $plugin_folder $plugin_wheel
    if ($LASTEXITCODE -ne 0) { Write-Host "ERROR: the engineering plugin's wheel did not unpack"; Set-Location $build_dir; Exit 1 }

    $plugin_version = & $venv_python (Join-Path $src "scripts\appBuild\config\window_build.py") check-plugin $plugin_folder
    if ($LASTEXITCODE -ne 0) {
        Write-Host "ERROR: this LumaViewPro branch does not take the plugin at Firmware '$Engineering' (the reason is above); build a pair that work together"
        Set-Location $build_dir
        Exit 1
    }
    Write-Host "Engineering plugin: $plugin_version, Firmware $Engineering ($plugin_sha)"

    $window_build = @{ plugin_folder = $plugin_folder }
    [System.IO.File]::WriteAllText((Join-Path $src "window_build.json"), ($window_build | ConvertTo-Json))
}

# ---------------------------------------------------------------------------
# Build EXE
# ---------------------------------------------------------------------------
Write-Phase "PyInstaller"
Set-Location $src
# License files may be in licenses/ (old) or docs/licenses/ (current)
if (Test-Path ".\licenses") {
    Copy-Item ".\licenses\*" -Destination ".\" -Force
} elseif (Test-Path ".\docs\licenses") {
    Copy-Item ".\docs\licenses\*" -Destination ".\" -Force
}
if (Test-Path ".\docs\LICENSE") {
    Copy-Item ".\docs\LICENSE" -Destination ".\" -Force
}

# The .spec file must be in the repo under scripts/appBuild/config/
$spec = ".\scripts\appBuild\config\lumaviewpro_win_release.spec"
if (-not (Test-Path $spec)) { Write-Host "ERROR: Spec file not found: $spec"; Set-Location $build_dir; Exit 1 }
$spec_contents = Get-Content $spec -Raw
if ($spec_contents -notmatch 'contents_directory\s*=\s*[''"]\.[''"]') {
    Write-Host "ERROR: The cloned spec file does not set contents_directory='.'."
    Write-Host "Push or build from a branch that contains the updated PyInstaller spec before creating a release build."
    Set-Location $build_dir
    Exit 1
}
Copy-Item $spec ".\lumaviewpro.spec"

Write-Host "Building executable..."
# DEBUG level so the record names PyInstaller's binary-dependency search
# directories -- WHERE each collected DLL came from. At WARN those lines are
# suppressed and a bad collected binary (e.g. a stale C runtime scavenged
# from the build box) is undiagnosable after the fact.
#
# Every line goes to its own file in the output folder; the console shows
# INFO and above. Written by this script, not left to the transcript, which
# in a reused Windows PowerShell 5.1 window holds no native output. Stderr is
# merged so PyInstaller's log reaches the file, which on 5.1 turns each line
# into an error record: "Continue" keeps the first one from ending the build,
# and the exit code decides.
$pyi_log = Join-Path $output_dir "pyinstaller_${version}_$build_log_ts.log"
$pyi_writer = New-Object System.IO.StreamWriter($pyi_log, $false, (New-Object System.Text.UTF8Encoding($false)))
$ErrorActionPreference = "Continue"
try {
    & $venv_python -m PyInstaller --log-level DEBUG .\lumaviewpro.spec 2>&1 | ForEach-Object {
        $line = "$_"
        $pyi_writer.WriteLine($line)
        if ($line -notmatch '^\d+ DEBUG: ' -and $line -notmatch '^\[DEBUG') { Write-Host $line }
    }
    $pyi_exit = $LASTEXITCODE
} finally {
    $ErrorActionPreference = "Stop"
    $pyi_writer.Close()
}
Write-Host "PyInstaller log: $pyi_log"
if ($pyi_exit -ne 0) { Write-Host "ERROR: PyInstaller failed"; Set-Location $build_dir; Exit 1 }

# Refuse a build whose exes do not carry the version resource handed to the
# spec: a blank resource ships a blank Details tab and no publisher's name.
foreach ($exe_name in @("lumaviewpro.exe", "rest_server\lumaviewpro_server.exe", "lvp_fx2_driver_step.exe")) {
    $resource = (Get-Item (Join-Path ".\dist\lumaviewpro" $exe_name)).VersionInfo
    if ($resource.CompanyName -ne $publisher_name -or $resource.ProductName -ne $product_installed -or $resource.ProductVersion -ne $version -or $resource.FileVersion -ne $wix_ver) {
        Write-Host "ERROR: $exe_name's version resource reads company '$($resource.CompanyName)', product '$($resource.ProductName)', product version '$($resource.ProductVersion)', file version '$($resource.FileVersion)'; the build handed over '$publisher_name', '$product_installed', '$version', '$wix_ver'."
        Set-Location $build_dir
        Exit 1
    }
    Write-Host "Version resource: $exe_name, $($resource.CompanyName), $($resource.ProductName), $($resource.ProductVersion), $($resource.FileVersion)"
}

# Only the output folder survives the _tmp cleanup, so every freeze
# diagnostic must land in it: the warn file is copied there and echoed into
# the transcript. Losing the warn file cost a full client
# round-trip diagnosing a module PyInstaller had flagged at build time.
Write-Host "--- PyInstaller warn file ---"
$warn_file = Get-ChildItem ".\build\lumaviewpro\warn-*.txt" -ErrorAction SilentlyContinue | Select-Object -First 1
if ($warn_file) {
    Get-Content $warn_file.FullName | Write-Host
    Copy-Item $warn_file.FullName (Join-Path $output_dir "pyinstaller_warn_${version}_$build_log_ts.txt") -Force
} else {
    Write-Host "WARNING: no PyInstaller warn file found under .\build\lumaviewpro\"
}

# Archive the PyInstaller TOC manifests beside the warn file. They record
# the absolute SOURCE path of every collected binary -- COLLECT-00.toc is
# the post-dedup set that actually ships (Analysis-00.toc alone can name a
# losing duplicate; the Splash and Tree channels bypass it entirely) --
# and the temp tree that holds them is deleted at the end of every build.
# Without this copy, "which directory did that DLL come from" is
# unanswerable for any shipped artifact.
#
# Named by build timestamp as well as version, because the version alone
# is not a build identity: consecutive builds of one version overwrote
# each other's manifests, leaving the survivor unattributable and
# defeating the purpose above. ${version} is braced deliberately -- a bare
# $version_ parses the underscore as part of the variable name and
# expands to nothing, silently dropping the version from the filename.
foreach ($toc in Get-ChildItem ".\build\lumaviewpro\*.toc" -ErrorAction SilentlyContinue) {
    Copy-Item $toc.FullName (Join-Path $output_dir ("pyinstaller_" + $toc.BaseName + "_${version}_$build_log_ts.toc")) -Force
}

# Dist census + hard gate: an exe missing a camera-SDK package cannot see
# that camera class and MUST NOT ship silently -- the gap only surfaces on
# a client machine otherwise. Folder presence covers the binary halves;
# the spec asserts the pure-Python halves inside the frozen archive.
Write-Host "--- Dist camera-stack census (.\dist\lumaviewpro) ---"
$critical_pkgs = @('pypylon', 'ids_peak', 'ids_peak_ipl')
$census_missing = @()
foreach ($pkg in $critical_pkgs) {
    if (Test-Path ".\dist\lumaviewpro\$pkg") {
        Write-Host "  ${pkg}: present"
    } else {
        Write-Host "  ${pkg}: MISSING"
        $census_missing += $pkg
    }
}
if ($census_missing.Count -gt 0) {
    Write-Host "ERROR: critical camera packages missing from the frozen dist: $($census_missing -join ', ')"
    Write-Host "The exe would silently lack support for those cameras on client machines."
    Set-Location $build_dir
    Exit 1
}

# Content census: folder presence is not completeness -- a package dir can
# exist while the DLLs beside its extension module were dropped or altered,
# and the exe then fails the import only on a client machine. The build
# venv's installed wheels are the single source of truth: every pyd/dll in
# the venv package dir must exist in dist with the same byte size (size
# inequality also catches post-collection mangling, e.g. compression).
# pypylon is deliberately NOT content-checked: its PyInstaller hook prunes
# files legitimately, so a venv diff would false-fail; folder presence
# above still covers it.
$content_pkgs = @('ids_peak', 'ids_peak_ipl')
$content_bad = @()
foreach ($pkg in $content_pkgs) {
    $src_dir = Join-Path $venv "Lib\site-packages\$pkg"
    if (-not (Test-Path $src_dir)) { continue }
    $binaries = Get-ChildItem -Path $src_dir -File | Where-Object { $_.Extension -in '.pyd', '.dll' }
    foreach ($bin in $binaries) {
        $dist_file = ".\dist\lumaviewpro\$pkg\$($bin.Name)"
        if (-not (Test-Path $dist_file)) {
            $content_bad += "$pkg\$($bin.Name) (missing from dist)"
        } elseif ((Get-Item $dist_file).Length -ne $bin.Length) {
            $content_bad += "$pkg\$($bin.Name) (dist $((Get-Item $dist_file).Length) bytes vs wheel $($bin.Length))"
        }
    }
}
if ($content_bad.Count -gt 0) {
    Write-Host "ERROR: camera-SDK package content incomplete or altered in dist:"
    $content_bad | ForEach-Object { Write-Host "  $_" }
    Set-Location $build_dir
    Exit 1
}
Write-Host "  content census: ids_peak* pyd/dll name+size verified against the build venv"
# CRT policy: the spec's post-COLLECT gate removes app-root
# msvcp140/concrt140 (an app-local copy shadows System32 for the whole
# process, and a stale one broke the IDS SDK's DLL init on client
# machines); the chained VC++ Redistributable supplies them system-wide
# instead. Re-assert here on the exact tree WiX packages: a build whose
# spec gate did not run must die here, not on a client machine.
foreach ($crt in @('msvcp140.dll', 'concrt140.dll')) {
    if (Test-Path ".\dist\lumaviewpro\$crt") {
        Write-Host "ERROR: $crt present at dist top level - the CRT policy gate in the spec did not run; refusing to package a bundle that shadows the system runtime"
        Set-Location $build_dir
        Exit 1
    }
}
if (-not (Test-Path ".\dist\lumaviewpro\vcruntime140.dll")) {
    Write-Host "ERROR: vcruntime140.dll missing at dist top level - python3xx.dll imports it; the exe cannot start"
    Set-Location $build_dir
    Exit 1
}
# Redist-version floor: the chained vc_redist must be at least as new as
# the newest VC runtime any bundled wheel carries (pypylon ships its own
# msvcp140 inside its package dir). With no app-root msvcp, those
# extensions resolve msvcp from System32 -- resolving to an OLDER copy
# than they were built against is a missing-entry-point crash waiting on
# exactly the machines the redist chain is meant to protect.
$vc_dlls = Get-ChildItem ".\dist\lumaviewpro" -Recurse -Include 'msvcp140*.dll', 'vcruntime140*.dll', 'concrt140*.dll', 'vcomp140*.dll', 'ucrtbase.dll'
Write-Host "  CRT census (path : FileVersion) - the build record of every C-runtime file that ships:"
foreach ($dll in $vc_dlls) {
    $rel = $dll.FullName.Substring((Resolve-Path ".\dist\lumaviewpro").Path.Length + 1)
    Write-Host "    $rel : $($dll.VersionInfo.FileVersion)"
}
if ($vc_redist_exe) {
    # Order on VS_FIXEDFILEINFO's numeric fields, never on the FileVersion
    # display string. Vendors stamp free text into that string -- a shipped
    # runtime here reads "14.16.27052.0 built by: cloudtest" -- and casting
    # such a string to [version] yields $null, so filtering the nulls away
    # dropped that file out of the maximum without a word in the log.
    # Dropping can only LOWER the maximum, so what it hid was a false PASS;
    # and had no candidate parsed at all the maximum would go $null, which
    # -lt compares as False, letting the gate approve a build whose floor it
    # never computed. The numeric fields cannot carry free text and cannot
    # fail to parse, so both holes close at the source.
    # ucrtbase is excluded because it versions on Windows build numbers
    # (10.x) against this family's 14.x and would always dominate. vcomp140
    # is censused but not yet floored: its version has never been recorded
    # in a build, and gating on an unmeasured value is how a green build
    # turns red for the wrong reason.
    $vc_candidates = @($vc_dlls | Where-Object {
        $_.Name -notlike 'ucrtbase*' -and $_.Name -notlike 'vcomp140*'
    })
    $max_vc = ($vc_candidates | ForEach-Object {
        [version]::new($_.VersionInfo.FileMajorPart, $_.VersionInfo.FileMinorPart,
                       $_.VersionInfo.FileBuildPart, $_.VersionInfo.FilePrivatePart)
    } | Measure-Object -Maximum).Maximum
    if ($null -eq $max_vc) {
        Write-Host "ERROR: CRT floor check derived no version from any of the $($vc_candidates.Count) censused VC runtime file(s) - refusing to certify a floor that was never computed"
        Set-Location $build_dir
        Exit 1
    }
    $redist_info = (Get-Item $vc_redist_exe).VersionInfo
    $redist_ver = [version]::new($redist_info.FileMajorPart, $redist_info.FileMinorPart,
                                 $redist_info.FileBuildPart, $redist_info.FilePrivatePart)
    Write-Host "  CRT floor check: newest bundled VC runtime $max_vc; chained redist $redist_ver"
    if ($redist_ver -lt $max_vc) {
        Write-Host "ERROR: chained vc_redist ($redist_ver) is older than the newest bundled VC runtime ($max_vc) - update dependencies\vc_redist.x64.exe"
        Set-Location $build_dir
        Exit 1
    }
}

# Create install directory
$install = ".\dist\$product"
New-Item $install -ItemType Directory -Force | Out-Null
Copy-Item ".\dist\lumaviewpro\*" -Destination $install -Recurse
$install = (Resolve-Path $install).Path
if ($signing_thumbprint) {
    Invoke-Sign (Join-Path $install "LumaViewPro.exe")
    Invoke-Sign (Join-Path $install "rest_server\lumaviewpro_server.exe")
    Invoke-Sign (Join-Path $install "lvp_fx2_driver_step.exe")
}

# The REST server is started once, on PyInstaller's output and only after the
# installer's copy of it is made above: the logs it writes must not ship.
Write-Host "--- REST server start (.\dist\lumaviewpro) ---"
$server_exe = (Resolve-Path ".\dist\lumaviewpro\rest_server\lumaviewpro_server.exe").Path
& $venv_python (Join-Path $src "scripts\appBuild\config\check_rest_server.py") $server_exe (Join-Path $src "data")
if ($LASTEXITCODE -ne 0) {
    Write-Host "ERROR: the REST server in this build does not serve (the reason is above)"
    Set-Location $build_dir
    Exit 1
}

# PyInstaller 6 may keep bundled resources under _internal even when the
# application executable stays at the install root. WiX only needs these
# assets at build time for branding, so detect whichever layout was produced.
$installer_assets_dir = $install
$installer_icon = Join-Path $installer_assets_dir "data\icons\icon.ico"
if (-not (Test-Path $installer_icon)) {
    $internal_assets_dir = Join-Path $install "_internal"
    $internal_icon = Join-Path $internal_assets_dir "data\icons\icon.ico"
    if (Test-Path $internal_icon) {
        $installer_assets_dir = $internal_assets_dir
        $installer_icon = $internal_icon
        Write-Host "Using PyInstaller _internal assets for installer branding"
    }
}

if (-not (Test-Path $installer_icon)) {
    Write-Host "ERROR: Installer icon not found in either $install\data\icons or $install\_internal\data\icons"
    Set-Location $build_dir
    Exit 1
}

# ---------------------------------------------------------------------------
# Build MSI
# ---------------------------------------------------------------------------
Write-Phase "WiX MSI"
$wix_dir = Join-Path $src "scripts\appBuild\build_exe\wix"
Set-Location $wix_dir

$msi = Join-Path $output_dir "$product.msi"

Write-Host "Building MSI..."
$msi_args = @(
    'build', '-arch', 'x64',
    '-d', "InstallFolderDir=$install",
    '-d', "InstallerAssetsDir=$installer_assets_dir",
    # No trailing backslash: a quoted native-command arg ending in '\'
    # makes the closing quote escape, which corrupts the whole arg list
    # once $wix_dir contains a space (e.g. a user profile with a space).
    # Package.wxs supplies the path separator, same as InstallFolderDir.
    '-d', "ProjectDir=$wix_dir",
    '-d', "ProductName=$product_installed",
    '-d', "Manufacturer=$publisher_name",
    '-d', "Version=$wix_ver"
)
# The Lumascope Classic driver package, in every build, as committed: signed
# once by -SignClassicDriver, so an unsigned build carries the same signed
# catalog. Checked first: the INF is the one its catalog was signed over,
# since Windows refuses a package whose INF has changed.
$driver_package_py = Join-Path $src "scripts\appBuild\config\driver_package.py"
$fx2_package = Join-Path $src "scripts\appBuild\build_exe\fx2_driver"
$fx2_driver_ver = & $venv_python $driver_package_py check $fx2_package
if ($LASTEXITCODE -ne 0) { Write-Host "ERROR: the Lumascope Classic driver package failed its check"; Set-Location $build_dir; Exit 1 }
$fx2_inf = Join-Path $fx2_package "Lumascope_Classic.inf"
$fx2_cat = Join-Path $fx2_package "Lumascope_Classic.cat"
Write-Host "Lumascope Classic driver package: DriverVer $fx2_driver_ver"
# Basler's USB camera driver package, from the one driver MSI in
# dependencies\: WiX's decompiler writes the MSI's Binary streams to files,
# basler_usb_driver.py copies the package's out under their installed names,
# and the package is checked as the Classic's is.
$basler_msi_dir = Join-Path $tmp "basler_usb_driver_msi"
$basler_package = Join-Path $tmp "basler_usb_driver"
$basler_wxs = Join-Path $basler_msi_dir "decompiled.wxs"
& $wix_exe msi decompile $pylon_msi -x $basler_msi_dir -o $basler_wxs
if ($LASTEXITCODE -ne 0) { Write-Host "ERROR: WiX could not decompile $pylon_msi"; Set-Location $build_dir; Exit 1 }
& $venv_python (Join-Path $src "scripts\appBuild\config\basler_usb_driver.py") lay-out $basler_wxs $basler_package
if ($LASTEXITCODE -ne 0) { Write-Host "ERROR: the Basler USB driver package was not laid out of $pylon_msi"; Set-Location $build_dir; Exit 1 }
$basler_driver_ver = & $venv_python $driver_package_py check $basler_package
if ($LASTEXITCODE -ne 0) { Write-Host "ERROR: the Basler USB driver package failed its check"; Set-Location $build_dir; Exit 1 }
Write-Host "Basler USB driver package: DriverVer $basler_driver_ver"
$msi_args += @('-d', "Fx2InfPath=$fx2_inf", '-d', "Fx2CatPath=$fx2_cat", '-d', "BaslerUsbDriverDir=$basler_package")
$msi_args += @('-out', $msi, 'Package.wxs', 'Folders.wxs')
& $wix_exe @msi_args

if ($LASTEXITCODE -ne 0) { Write-Host "ERROR: MSI build failed"; Set-Location $build_dir; Exit 1 }
if ($signing_thumbprint) { Invoke-Sign $msi }
Write-Host "MSI: $msi"

# ---------------------------------------------------------------------------
# Build Bundle (if dependencies available)
# ---------------------------------------------------------------------------
$bundle = ""
# Distinguishes "no bundle was attempted" (a deliberate MSI-only build) from
# "a bundle was attempted and failed". Both leave $bundle empty, so $bundle
# alone cannot tell the summary below which happened.
$bundle_failed = $false
if ($vc_redist_exe) {
    Write-Host "`n--- WiX Bundle ---"
    $bundle = Join-Path $output_dir "$product-setup.exe"

    # Find BAL extension. Hand-placed in dependencies\ like every other
    # build prerequisite. It used to be the sole exception -- tracked in
    # this repo -- which is how a 1.6 MB binary rode every source-ZIP
    # download of a public repo. It is no longer in the repo, so this is
    # the only place it can come from.
    #
    # No feed fallback. The extension is version-pinned by virtue of being
    # a file we placed; `wix extension add -g` fetches whatever the feed
    # currently serves, and nothing here inspects the extension's version
    # -- the check above reads the WiX TOOLCHAIN version, which a v7-era
    # BAL extension passes untouched. A feed-fetched extension is
    # therefore the one way a bundle can look clean here and still fail
    # 0x80070057 on every customer machine.
    $bal_dll = Join-Path $deps "WixToolset.BootstrapperApplications.wixext.dll"
    if (Test-Path $bal_dll) { $ext = $bal_dll }
    else {
        Write-Host "ERROR: WiX BAL extension not found. Looked in:"
        Write-Host "  $bal_dll"
        Write-Host "  Place WixToolset.BootstrapperApplications.wixext.dll there."
        Write-Host "  The archived copy lives in the Firmware repo under"
        Write-Host "  tools\appbuild\deps\. It is byte-identical to the"
        Write-Host "  WixToolset.BootstrapperApplications.wixext nuget package and is"
        Write-Host "  pinned to a v4-v6-compatible version on purpose."
        Set-Location $build_dir
        Exit 1
    }

    Write-Host "Building bundle..."
    $bundle_args = @(
        'build', '-arch', 'x64',
        '-ext', $ext,
        '-d', "LVPInstallFolderDir=$install",
        '-d', "InstallerAssetsDir=$installer_assets_dir",
        '-d', "LVPMsiDir=$msi",
        '-d', "VCRedistExe=$vc_redist_exe",
        '-d', "ProductName=$product_installed",
        '-d', "Manufacturer=$publisher_name",
        '-d', "ProductVersion=$wix_ver"
    )
    # Pass optional IDS Peak runtime EXE + setup.iss. Bundle.wxs gates the
    # IDS Peak ExePackage on these defines, so absence -> not chained.
    if ($ids_peak_exe -and $ids_peak_iss) {
        $bundle_args += @(
            '-d', "IDSPeakExe=$ids_peak_exe",
            '-d', "IDSPeakSetupIss=$ids_peak_iss"
        )
    }
    $bundle_args += @('-out', $bundle, 'Bundle.wxs')
    & $wix_exe @bundle_args

    if ($LASTEXITCODE -ne 0) {
        Write-Host "ERROR: Bundle build failed (wix exit $LASTEXITCODE)"
        $bundle = ""
        $bundle_failed = $true
    } else {
        if ($signing_thumbprint) {
            # The bundle's engine is signed apart and put back before the
            # bundle itself is signed, as WiX documents for Burn.
            $engine = Join-Path $output_dir "engine.exe"
            & $wix_exe burn detach $bundle -engine $engine
            if ($LASTEXITCODE -ne 0) { Write-Host "ERROR: wix burn detach failed (exit $LASTEXITCODE)"; Set-Location $build_dir; Exit 1 }
            Invoke-Sign $engine
            & $wix_exe burn reattach $bundle -engine $engine -o $bundle
            if ($LASTEXITCODE -ne 0) { Write-Host "ERROR: wix burn reattach failed (exit $LASTEXITCODE)"; Set-Location $build_dir; Exit 1 }
            Remove-Item $engine
            Invoke-Sign $bundle
        }
        Write-Host "Bundle: $bundle"
    }
}

# ---------------------------------------------------------------------------
# Done
# ---------------------------------------------------------------------------
Set-Location $build_dir

# Clean temp (clone + logs + build artifacts)
Remove-Item $tmp -Recurse -Force -ErrorAction SilentlyContinue

Write-Host "`n======================================="
if ($bundle_failed) {
    Write-Host "  BUILD INCOMPLETE - the bundle failed"
} else {
    Write-Host "  BUILD COMPLETE"
}
Write-Host "======================================="
Write-Host "  MSI:      $msi"
# A failed bundle must appear here. Omitting the line is how an attempted-
# and-failed bundle became indistinguishable from a deliberate MSI-only
# build, which prints no Bundle line either.
if ($bundle_failed) {
    Write-Host "  Bundle:   FAILED - see the wix errors above; the MSI above is still usable"
} elseif ($bundle -and (Test-Path $bundle)) {
    Write-Host "  Bundle:   $bundle"
}
Write-Host "  Output:   $output_dir"
Write-Host "  Version:  $version"
Write-Host "  Git SHA:  $git_sha_short  ($git_sha)"
Write-Host "  Build ID: $build_id"
Write-Host "  Plugin:   $(if ($Engineering) {"engineering plugin $plugin_version (Firmware $Engineering, $plugin_sha) - NOT for customers"} else {'none (the customer build)'})"
# One consolidated receipt of what the installer actually carries. The
# per-dependency "Found X" / "No X" lines are 600 lines earlier and read as
# routine chatter; a driver that silently did not ship is the single most
# expensive thing to discover later, so it gets stated where the builder
# already looks.
$dep_receipt = @(
    "BaslerUsbDriver=in the MSI (DriverVer $basler_driver_ver)"
    "VCRedist=$(if ($vc_redist_exe) {'bundled'} else {'NOT BUNDLED'})"
    "IDS=$(if ($ids_peak_exe -and $ids_peak_iss) {'bundled'} else {'NOT BUNDLED'})"
    "ClassicDriver=bundled (DriverVer $fx2_driver_ver)"
) -join '  '
Write-Host "  Drivers:  $dep_receipt"
Write-Host "  Signed:   $(if ($signing_thumbprint) {"yes, $signed_count files verified ($signing_name, $signing_thumbprint)"} else {'NO'})"
Write-Host "  Log:      $build_log"
Write-Host "  Ended:    $(Get-Date -Format 'yyyy-MM-dd HH:mm:ss')"
Write-Host "======================================="

# Copy the build log into the output dir, completing that folder's record
# of this build: installer, bundle, log, warn file and TOC manifests.
#
# The transcript cannot be written there directly -- it opens at the top of
# the run, and $output_dir's name depends on $version, which is not known
# until the clone succeeds. So the log starts at the $artifacts root and is
# copied here at the end. That root copy is kept as well: it is the only
# record of a run that stopped before the output folder was made.
if (Test-Path $output_dir) {
    try {
        Copy-Item $build_log -Destination (Join-Path $output_dir "build.log") -Force
    } catch {
        Write-Host "Note: build.log copy into $output_dir failed: $_"
    }
}

} finally {
    Stop-Transcript | Out-Null
}

# Non-zero ONLY when a bundle was attempted and failed. A deliberate MSI-only
# build never attempted one and still exits 0, which several documented
# workflows rely on.
#
# Placed after the build.log copy deliberately: every Exit above it skips that
# copy, so exiting at the failure site would leave the output folder without
# the log of the one run that most needs it.
if ($bundle_failed) { Exit 1 }
