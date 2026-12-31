@echo off
rem ---------------------------------------------------------------------------
rem  Local LLM Bench - https://localllmbench.io
rem  One file to measure how fast this PC runs local AI models.
rem
rem  What it does, all inside the folder LocalLLMBench of your user:
rem    1. If there is no Python, downloads the official portable one (python.org)
rem       and checks its SHA256. It is not installed and nothing is changed.
rem    2. Downloads the kit from https://github.com/aabenitez/local-llm-bench
rem    3. Runs its tools\start.py, which downloads the right llama.cpp for this
rem       PC, checks it, and opens the control panel in the browser.
rem  It needs no administrator rights. Nothing is published unless you accept.
rem  To remove it: delete that folder. The models stay in .cache\huggingface
rem ---------------------------------------------------------------------------
setlocal
title Local LLM Bench
set "DIR=%USERPROFILE%\LocalLLMBench"
set "CURL=%SystemRoot%\System32\curl.exe"
set "TAR=%SystemRoot%\System32\tar.exe"
set "PYV=3.14.11"
set "PYSHA=52b9775fe08eb7344068fb2ea161482cd78fdccbbe921603271cd60aaaec5964"
if not defined LLM_BENCH_KIT set "LLM_BENCH_KIT=https://github.com/aabenitez/local-llm-bench/archive/refs/heads/main.zip"

echo.
echo   Local LLM Bench - localllmbench.io
echo   %DIR%
echo.
if not exist "%CURL%" goto old
if not exist "%TAR%" goto old
if not exist "%DIR%" mkdir "%DIR%"
cd /d "%DIR%" || goto fail

rem --- Python: the one of this PC if it works, or a portable copy
set "PY="
python -c "import sys; sys.exit(sys.version_info < (3, 8) or sys.maxsize < 2**32)" >nul 2>nul && set "PY=python"
if not defined PY if exist "python\ok.txt" set "PY=%DIR%\python\python.exe"
if defined PY goto kit
echo   [1/2] Python %PYV%...
if exist python rmdir /s /q python
"%CURL%" -fL --retry 3 --progress-bar --ssl-revoke-best-effort -o python.zip "https://www.python.org/ftp/python/%PYV%/python-%PYV%-embed-amd64.zip" || goto net
certutil -hashfile python.zip SHA256 | findstr /i /x "%PYSHA%" >nul || goto hash
mkdir python
"%TAR%" -xf python.zip -C python || goto fail
del python.zip
rem Without this file, Python finds the kit's modules as usual
del python\python*._pth
echo %PYV%> python\ok.txt
set "PY=%DIR%\python\python.exe"

:kit
echo   [2/2] Kit...
if exist kit_new rmdir /s /q kit_new
mkdir kit_new
"%CURL%" -fL --retry 3 --progress-bar --ssl-revoke-best-effort -o kit.zip "%LLM_BENCH_KIT%"
if errorlevel 1 goto oldkit
"%TAR%" -xf kit.zip -C kit_new --strip-components=1 || goto oldkit
del kit.zip
if not exist kit_new\tools\start.py goto oldkit
rem The raw results of earlier runs are kept
if exist kit\results move kit\results kit_new\results >nul
if exist kit rmdir /s /q kit
move kit_new kit >nul
goto run
:oldkit
rem No connection: use the kit from the last time, if there is one
if exist kit_new rmdir /s /q kit_new
if not exist kit\tools\start.py goto net

:run
echo.
"%PY%" kit\tools\start.py --dir "%DIR%" %*
if errorlevel 1 goto end
exit /b 0

:net
echo.
echo   Could not download. Check the connection and try again.
echo   No se pudo descargar. Revisa la conexion y proba de nuevo.
goto end
:hash
del python.zip
echo.
echo   The Python download is not the expected file and was deleted. Try again.
echo   La descarga de Python no es el archivo esperado y se borro. Proba de nuevo.
goto end
:old
echo   This needs Windows 10 (1803) or newer. / Hace falta Windows 10 (1803) o mas nuevo.
goto end
:fail
echo.
echo   Could not write in %DIR%
echo   No se pudo escribir en %DIR%
:end
echo.
pause
exit /b 1
