@echo off
title BTD6 - mock trainer server
cd /d "%~dp0" || (echo btd6_ai folder not found & pause & exit /b 1)
set "PY="
py -3 -c "import sys" >nul 2>nul && set "PY=py -3"
if not defined PY (python -c "import sys" >nul 2>nul && set "PY=python")
if not defined PY (
  for /d %%D in ("%LOCALAPPDATA%\Programs\Python\Python3*") do (
    if exist "%%D\python.exe" set PY="%%D\python.exe"
  )
)
if not defined PY (echo Python not found & pause & exit /b 1)
%PY% mock_server.py --host 0.0.0.0 --port 8765
echo.
pause
