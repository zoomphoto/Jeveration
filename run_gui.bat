@echo off
setlocal
cd /d "%~dp0"
set "HF_HOME=D:\jeveration-cache\hf-home"
set "TRITON_CACHE_DIR=D:\jeveration-cache\triton-cache"
set "TORCHINDUCTOR_CACHE_DIR=D:\jeveration-cache\torchinductor-cache"
".venv\Scripts\python.exe" gui.py --open %*
pause
