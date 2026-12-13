@echo off
rem Starts llama-server in router mode: every model in the cache is available
rem in the chat's model picker and they are loaded one at a time.
rem Each model's settings are in models.ini, looked up in the same folder as
rem this file.
rem Usage: double click, or from a terminal:  run.bat
setlocal

set "SCRIPT_DIR=%~dp0"
if not defined PRESET set "PRESET=%SCRIPT_DIR%models.ini"
if not defined PORT set "PORT=8080"

rem --- Find llama-server.exe ------------------------------------------------
rem 1) If LLAMA_DIR is set, look there.
rem 2) Otherwise, in a "llama.cpp" folder next to this file.
rem 3) Otherwise, in the PATH (for example if it was installed with winget).
set "SERVER="
if defined LLAMA_DIR if exist "%LLAMA_DIR%\llama-server.exe" set "SERVER=%LLAMA_DIR%\llama-server.exe"
if defined LLAMA_DIR if exist "%LLAMA_DIR%\build\bin\Release\llama-server.exe" set "SERVER=%LLAMA_DIR%\build\bin\Release\llama-server.exe"
if not defined SERVER if exist "%SCRIPT_DIR%llama.cpp\llama-server.exe" set "SERVER=%SCRIPT_DIR%llama.cpp\llama-server.exe"
if not defined SERVER if exist "%SCRIPT_DIR%llama.cpp\build\bin\Release\llama-server.exe" set "SERVER=%SCRIPT_DIR%llama.cpp\build\bin\Release\llama-server.exe"
if not defined SERVER for /f "delims=" %%i in ('where llama-server 2^>nul') do if not defined SERVER set "SERVER=%%i"

if not defined SERVER goto :no_server
if not exist "%PRESET%" goto :no_preset

rem --- If a llama-server is already running, stop it -------------------------
tasklist /FI "IMAGENAME eq llama-server.exe" 2>nul | find /I "llama-server.exe" >nul
if not errorlevel 1 (
  echo ^>^> Stopping the running llama-server...
  taskkill /IM llama-server.exe /F >nul 2>&1
  timeout /t 2 /nobreak >nul
)

echo ^>^> Router mode ^| presets: %PRESET% ^| http://127.0.0.1:%PORT%

rem Important: device, context, etc. do NOT go here. Command-line options
rem override the presets, so all of that lives in models.ini.
"%SERVER%" --models-preset "%PRESET%" --models-max 1 --host 127.0.0.1 --port %PORT%
goto :fin

:no_server
echo Error: llama-server.exe not found
echo        Set the folder where it is, for example:
echo        set LLAMA_DIR=C:\llama.cpp
echo        run.bat
goto :fin

:no_preset
echo Error: presets file not found at %PRESET%

:fin
echo.
pause
endlocal
