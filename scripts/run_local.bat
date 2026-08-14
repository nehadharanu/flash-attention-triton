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

setlocal

set "VSWHERE=%ProgramFiles(x86)%\Microsoft Visual Studio\Installer\vswhere.exe"
if not exist "%VSWHERE%" (
    echo ERROR: vswhere.exe not found. Install Visual Studio Build Tools with
    echo the "Desktop development with C++" workload.
    exit /b 1
)

for /f "usebackq tokens=*" %%i in (`"%VSWHERE%" -latest -products * ^
    -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64 ^
    -property installationPath`) do set "VSPATH=%%i"

if not defined VSPATH (
    echo ERROR: no MSVC C++ toolchain found. Install the
    echo "Desktop development with C++" workload in the Visual Studio Installer.
    exit /b 1
)

call "%VSPATH%\VC\Auxiliary\Build\vcvars64.bat" >nul
if errorlevel 1 (
    echo ERROR: vcvars64.bat failed.
    exit /b 1
)

"%~dp0..\.venv\Scripts\python.exe" %*
