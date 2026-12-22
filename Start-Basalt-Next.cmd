@echo off
setlocal
set "ROOT=%~dp0"
set "TMPDIR="
set "PATH=%ROOT%deps\nvidia\cuda_runtime\bin\x64;%ROOT%deps\nvidia\cuda_runtime\bin;%ROOT%bin;%PATH%"
set "PYTHONPATH=%ROOT%deps;%ROOT%"
if defined BASALT_PYTHON (
  "%BASALT_PYTHON%" -B "%ROOT%launch.py" %*
) else (
  py -3.12 -B "%ROOT%launch.py" %*
)
exit /b %errorlevel%
