@echo off
REM Opens the control panel (tools\panel.py) in the browser. Needs Python 3.8+.
REM Example:  panel.bat --port 9000
where python >nul 2>nul
if %errorlevel%==0 (python "%~dp0tools\panel.py" %*) else (py "%~dp0tools\panel.py" %*)
