@echo off
REM Run anything in this repo on Windows with the MSVC toolchain on PATH.
REM
REM Triton JITs each kernel by shelling out to a C compiler; on Windows that is
REM MSVC's cl.exe, which is not on PATH unless a developer prompt has been
REM initialised. Without this you get an opaque "cl.exe not found" or a linker
REM failure the first time a kernel compiles.
REM
REM   scripts\run_local.bat -m pytest -q
REM   scripts\run_local.bat benchmarks\bench.py --config gpt2 --causal
REM
REM On Linux none of this is needed -- see scripts/runpod_setup.sh.
REM
REM Note: VS 2019's own vcvars64.bat prints "'vswhere.exe' is not recognized"
REM on some installs. It is harmless -- vcvars still returns 0 and puts cl.exe
REM on PATH. The message does not come from this script.

setlocal

set "VSWHERE=%ProgramFiles(x86)%\Microsoft Visual Studio\Installer\vswhere.exe"
if not exist "%VSWHERE%" (
    echo ERROR: vswhere.exe not found at "%VSWHERE%".
    echo Install Visual Studio Build Tools with the "Desktop development with C++" workload.
    exit /b 1
)

REM Captured via a temp file rather than `for /f`: the backquote form re-parses
REM the command line, and the parentheses in "Program Files (x86)" break the
REM quoting in ways that fail *silently* -- leaving VSPATH set to junk instead of
REM unset, so the guard below never fires.
set "VSPATH="
set "VSPATH_TMP=%TEMP%\_fa_vspath.txt"
"%VSWHERE%" -latest -products * -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64 -property installationPath > "%VSPATH_TMP%" 2>nul
if exist "%VSPATH_TMP%" set /p VSPATH=<"%VSPATH_TMP%"
del "%VSPATH_TMP%" 2>nul

if not defined VSPATH (
    echo ERROR: no MSVC C++ toolchain found.
    echo Install the "Desktop development with C++" workload in the Visual Studio Installer.
    exit /b 1
)

if not exist "%VSPATH%\VC\Auxiliary\Build\vcvars64.bat" (
    echo ERROR: vcvars64.bat missing under "%VSPATH%".
    exit /b 1
)

call "%VSPATH%\VC\Auxiliary\Build\vcvars64.bat" >nul
if errorlevel 1 (
    echo ERROR: vcvars64.bat failed.
    exit /b 1
)

REM Fail loudly here rather than deep inside a Triton compile.
where cl.exe >nul 2>&1
if errorlevel 1 (
    echo ERROR: cl.exe still not on PATH after initialising the toolchain.
    exit /b 1
)

if not exist "%~dp0..\.venv\Scripts\python.exe" (
    echo ERROR: .venv not found. See the Windows section of README.md.
    exit /b 1
)

"%~dp0..\.venv\Scripts\python.exe" %*
