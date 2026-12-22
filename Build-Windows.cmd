@echo off
setlocal
cd /d "%~dp0" || exit /b 1
if not defined CUDA_PATH set "CUDA_PATH=%ProgramFiles%\NVIDIA GPU Computing Toolkit\CUDA\v13.5"
if not exist "%CUDA_PATH%\include\cuda.h" (
    echo CUDA Toolkit not found. Set CUDA_PATH to its root directory. 1>&2
    exit /b 1
)
if not defined VSCMD_VER (
    if not exist "%ProgramFiles(x86)%\Microsoft Visual Studio\2022\BuildTools\Common7\Tools\VsDevCmd.bat" (
        echo Run from an x64 Native Tools Command Prompt for VS 2022. 1>&2
        exit /b 1
    )
    call "%ProgramFiles(x86)%\Microsoft Visual Studio\2022\BuildTools\Common7\Tools\VsDevCmd.bat" -arch=x64 -host_arch=x64
    if errorlevel 1 exit /b 1
)
set "PATH=%CD%\.venv\Scripts;%CUDA_PATH%\bin;%CUDA_PATH%\bin\x64;%PATH%"
set "SDK_VERSION="
for /f "tokens=3" %%V in ('findstr /B /C:"#define CUDA_VERSION " "%CUDA_PATH%\include\cuda.h"') do set "SDK_VERSION=%%V"
if not defined SDK_VERSION exit /b 1
if not defined CMAKE_BUILD_PARALLEL_LEVEL set CMAKE_BUILD_PARALLEL_LEVEL=4
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release -DCMAKE_CUDA_ARCHITECTURES=86 -DBASALT_MODELS=qwen4exp -DBUILD_TESTING=ON "-DCMAKE_CXX_FLAGS:STRING=/DWIN32 /D_WINDOWS /EHsc /DCUDA_VERSION=%SDK_VERSION%" || exit /b 1
cmake --build build --target basalt || exit /b 1
if not exist bin\basalt.exe exit /b 1
echo Ready: bin\basalt.exe
