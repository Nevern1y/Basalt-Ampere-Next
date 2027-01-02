@echo off
setlocal
set "ROOT=%~dp0"
set "TMPDIR="
set "PATH=%ROOT%deps\nvidia\cuda_runtime\bin\x64;%ROOT%deps\nvidia\cuda_runtime\bin;%ROOT%bin;%PATH%"
set "PYTHONPATH=%ROOT%deps;%ROOT%"
set "PYTHONUTF8=1"
if not defined BASALT_PYTHON if exist "%ROOT%.venv\Scripts\python.exe" set "BASALT_PYTHON=%ROOT%.venv\Scripts\python.exe"
if not defined BASALT_PYTHON if defined VIRTUAL_ENV if exist "%VIRTUAL_ENV%\Scripts\python.exe" set "BASALT_PYTHON=%VIRTUAL_ENV%\Scripts\python.exe"
if defined BASALT_PYTHON (
  "%BASALT_PYTHON%" -B "%ROOT%launch.py" %*
  goto :done
)
python -c "import sys;sys.exit(not ((3, 12) <= sys.version_info[:2] < (3, 16)))" >nul 2>&1
if not errorlevel 1 (
  python -B "%ROOT%launch.py" %*
  goto :done
)
py -3.12 -c "import sys" >nul 2>&1 || (
  echo Install Python 3.12 or set BASALT_PYTHON. 1>&2
  exit /b 2
)
py -3.12 -B "%ROOT%launch.py" %*
:done
exit /b %errorlevel%
