@echo off
title Bulguksa viewer - close this window to stop
start "" /min cmd /c "ping -n 3 127.0.0.1 >nul & start http://127.0.0.1:8790/"
python -m http.server 8790 --bind 127.0.0.1 --directory "%~dp0."
pause
