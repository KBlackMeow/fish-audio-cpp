@echo off
rem One-step Windows build of fish-server into build_v143\.
rem Run it from any terminal, or double-click it in Explorer.
setlocal
set "VCVARS=C:\Program Files\Microsoft Visual Studio\18\Professional\VC\Auxiliary\Build\vcvars64.bat"
set "RESULT=1"
cd /d "%~dp0.."

if not exist "%VCVARS%" (
    echo ERROR: Visual Studio not found. Edit VCVARS in %~f0
    goto done
)

tasklist /fi "imagename eq fish-server.exe" | "%SystemRoot%\System32\find.exe" /i "fish-server.exe" >nul
if not errorlevel 1 (
    echo ERROR: fish-server is running. Stop it first: press Ctrl+C in its window.
    goto done
)

call "%VCVARS%" -vcvars_ver=14.44 >nul 2>&1

rem Header changes are not always detected, so recompile every project source.
powershell -NoProfile -Command "Get-ChildItem src, tests -Recurse -Include *.cc, *.cu | ForEach-Object { $_.LastWriteTime = Get-Date }"

if not exist build_v143\CMakeCache.txt (
    cmake -S . -B build_v143 -G "NMake Makefiles" -DCMAKE_BUILD_TYPE=Release -DCMAKE_POLICY_VERSION_MINIMUM=3.5
    if errorlevel 1 goto failed
)

cmake --build build_v143 --target fish-server
if errorlevel 1 goto failed

echo.
echo BUILD OK: %CD%\build_v143\fish-server.exe
set "RESULT=0"
goto done

:failed
echo.
echo BUILD FAILED. Scroll up to the first line containing "error".

:done
rem Keep the window open when started by double-click.
echo %cmdcmdline% | "%SystemRoot%\System32\find.exe" /i "%~f0" >nul
if not errorlevel 1 pause
exit /b %RESULT%
