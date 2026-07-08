@echo off
setlocal

if "%BLF_PORT%"=="" set "BLF_PORT=8000"
if "%BLF_HOST%"=="" set "BLF_HOST=127.0.0.1"
if "%BLF_BACKEND%"=="" set "BLF_BACKEND=demo"
if "%BLF_PYTHON%"=="" set "BLF_PYTHON=python"

set "PYTHONPATH=src"
"%BLF_PYTHON%" -m bias_localization_framework.cli serve --backend "%BLF_BACKEND%" --host "%BLF_HOST%" --port "%BLF_PORT%"

