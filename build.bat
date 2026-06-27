@echo off

set CONFIG=Debug
if /i "%1"=="release" set CONFIG=Release

set BUILD_DIR=out\build\x64-%CONFIG%

set VSDEVCMD="C:\Program Files\Microsoft Visual Studio\18\Community\Common7\Tools\VsDevCmd.bat"

echo [BUILD] Config: %CONFIG%
echo [BUILD] Output: %BUILD_DIR%

call %VSDEVCMD% -arch=amd64 > nul 2>&1

cmake -S . -B %BUILD_DIR% -G Ninja -DCMAKE_BUILD_TYPE=%CONFIG%
if %ERRORLEVEL% neq 0 (
    echo [BUILD] CMake configure failed.
    exit /b %ERRORLEVEL%
)

cmake --build %BUILD_DIR% --config %CONFIG%
if %ERRORLEVEL% neq 0 (
    echo [BUILD] Build failed.
    exit /b %ERRORLEVEL%
)

echo [BUILD] Success: %BUILD_DIR%\CMakeProject2\CMakeProject2.exe
