@echo off
REM LumaViewPro Windows install script
REM Scans for Python 3.12-3.13 and installs the dependencies into a virtual
REM environment, venv\ in the source folder, as install_mac.sh and
REM install_linux.sh do: another program's pip install cannot move
REM LumaViewPro's packages there, and LumaViewPro's pins move no other
REM program's.
REM
REM Usage:
REM   install_windows.bat

setlocal

echo =========================================
echo  LumaViewPro Installer
echo =========================================
echo.

REM --- Find project root (parent of scripts/) ---
pushd "%~dp0.."
set "PROJECT_DIR=%CD%"
popd
set "VENV_DIR=%PROJECT_DIR%\venv"
set "FIND_SCRIPT=%~dp0_find_python.py"

REM --- Find a Python to bootstrap with ---
set "BOOT_PY="
py --version >nul 2>&1 && set "BOOT_PY=py" && goto :have_boot
python --version >nul 2>&1 && set "BOOT_PY=python" && goto :have_boot
python3 --version >nul 2>&1 && set "BOOT_PY=python3" && goto :have_boot

echo Error: No Python installation found.
echo Install Python 3.12 or 3.13 from https://www.python.org/downloads/
echo Make sure to check "Add python.exe to PATH" during installation.
pause
exit /b 1

:have_boot
REM --- Run Python discovery helper ---
REM _find_python.py prints the best Python command to stdout
%BOOT_PY% "%FIND_SCRIPT%" > "%TEMP%\lvp_python_cmd.txt" 2>nul
set /p BEST_PY=<"%TEMP%\lvp_python_cmd.txt"
del "%TEMP%\lvp_python_cmd.txt" >nul 2>nul

if "%BEST_PY%"=="" goto :no_python
if "%BEST_PY%"=="ERROR" goto :no_python
goto :have_python

:no_python
echo Error: No suitable Python 3.12-3.13 found.
echo Install Python 3.12 or 3.13 from https://www.python.org/downloads/
pause
exit /b 1

:have_python
REM Show what we found
%BEST_PY% -c "import sys; v=sys.version_info; print('Python '+str(v.major)+'.'+str(v.minor)+'.'+str(v.micro))"
echo Using: %BEST_PY%
echo.

echo Installing into %VENV_DIR%...
echo.

REM --- Check for existing venv ---
if exist "%VENV_DIR%\Scripts\python.exe" (
    echo Virtual environment already exists.
    echo Updating dependencies...
    goto :venv_install_deps
)

REM --- Create virtual environment ---
echo Creating virtual environment...
%BEST_PY% -m venv "%VENV_DIR%"
if errorlevel 1 (
    echo Error: Failed to create virtual environment.
    pause
    exit /b 1
)

:venv_install_deps
echo.
echo Installing dependencies...
call "%VENV_DIR%\Scripts\python" -m pip install --upgrade pip --quiet
call "%VENV_DIR%\Scripts\pip" install -r "%PROJECT_DIR%\requirements.txt"
if errorlevel 1 (
    echo.
    echo Error: pip install failed.
    pause
    exit /b 1
)
call "%VENV_DIR%\Scripts\python" "%PROJECT_DIR%\scripts\install_lumascope_pth.py"
if errorlevel 1 (
    pause
    exit /b 1
)
call "%VENV_DIR%\Scripts\python" "%PROJECT_DIR%\scripts\install_gpu_preference.py"
if errorlevel 1 (
    pause
    exit /b 1
)

REM --- Create run.bat using venv Python ---
>"%PROJECT_DIR%\run.bat" (
    echo @echo off
    echo cd /d "%%~dp0"
    echo call "%%~dp0venv\Scripts\python.exe" lumaviewpro_qt.py %%*
)

>"%PROJECT_DIR%\run_simulate.bat" (
    echo @echo off
    echo cd /d "%%~dp0"
    echo call "%%~dp0venv\Scripts\python.exe" lumaviewpro_qt.py --simulate %%*
)

:done
echo.
echo =========================================
echo  LumaViewPro installation complete!
echo =========================================
echo.
echo  To run LumaViewPro:
echo    Double-click run.bat in %PROJECT_DIR%
echo.
echo  To run in simulate mode (no hardware):
echo    Double-click run_simulate.bat
echo.
echo  For a scope with a Basler or IDS camera, install that camera's SDK separately:
echo    Basler pylon: https://docs.baslerweb.com/pylon-software-suite
echo    IDS peak:     https://en.ids-imaging.com/ids-peak.html
echo  The simulator and a Classic scope need no camera SDK.
echo.
pause
