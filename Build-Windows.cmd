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
if not defined CMAKE_BUILD_PARALLEL_LEVEL set "CMAKE_BUILD_PARALLEL_LEVEL=2"
if not defined BASALT_BUILD_DIR set "BASALT_BUILD_DIR=%CD%\build"
if not defined BASALT_BIN_DIR set "BASALT_BIN_DIR=%CD%\bin"
if not defined BASALT_MODELS set "BASALT_MODELS=all"
if not defined CMAKE_CUDA_ARCHITECTURES set "CMAKE_CUDA_ARCHITECTURES=86"
if not "%CMAKE_CUDA_ARCHITECTURES%"=="80" if not "%CMAKE_CUDA_ARCHITECTURES%"=="86" if not "%CMAKE_CUDA_ARCHITECTURES%"=="89" (
    echo Choose one CUDA architecture per build: 80, 86 or 89. 1>&2
    exit /b 2
)
if not defined BUILD_TESTING set "BUILD_TESTING=ON"
if not defined WERROR set "WERROR=OFF"
cmake -S . -B "%BASALT_BUILD_DIR%" -G Ninja -DCMAKE_BUILD_TYPE=Release ^
    "-DCMAKE_CUDA_ARCHITECTURES=%CMAKE_CUDA_ARCHITECTURES%" "-DBASALT_MODELS=%BASALT_MODELS%" ^
    -DBASALT_PYTHON_ENV=OFF "-DBASALT_BIN_DIR:PATH=%BASALT_BIN_DIR%" "-DBUILD_TESTING=%BUILD_TESTING%" "-DWERROR=%WERROR%" || exit /b 1
set "TARGETS=basalt basalt-vision basalt-device basalt-bench"
cmake --build "%BASALT_BUILD_DIR%" --target %TARGETS% || exit /b 1
if not exist "%BASALT_BIN_DIR%\basalt.exe" exit /b 1
echo Ready: "%BASALT_BIN_DIR%\basalt.exe"
