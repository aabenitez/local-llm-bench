@echo off
REM Launcher: runs the script without changing the system ExecutionPolicy.
REM Example:  quick_bench.bat -Only "gpt-oss-20b,lfm2.5-8b-q4"
powershell -NoProfile -ExecutionPolicy Bypass -File "%~dp0quick_bench.ps1" %*
