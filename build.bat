@echo off

set CONFIG=Debug
if /i "%1"=="release" set CONFIG=Release

set BUILD_DIR=out\build\x64-%CONFIG%

echo [BUILD] Config: %CONFIG%
echo [BUILD] Output: %BUILD_DIR%

cmake -S . -B %BUILD_DIR% -DCMAKE_BUILD_TYPE=%CONFIG% 2>&1
if %ERRORLEVEL% neq 0 (
    echo [BUILD] CMake configure failed.
    exit /b %ERRORLEVEL%
)

cmake --build %BUILD_DIR% --config %CONFIG% 2>&1
if %ERRORLEVEL% neq 0 (
    echo [BUILD] Build failed.
    exit /b %ERRORLEVEL%
)

echo [BUILD] Success: %BUILD_DIR%\CMakeProject2\%CONFIG%\CMakeProject2.exe
