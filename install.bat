@echo off
setlocal

REM XTTS Fine-tune WebUI v2.0.0 installer (FastAPI + embedded SPA, 0 Node.js required)
REM Usage:
REM   install.bat          -> CUDA 12.4 PyTorch (default, NVIDIA GPU)
REM   install.bat cu121    -> CUDA 12.1 PyTorch
REM   install.bat cu118    -> CUDA 11.8 PyTorch
REM   install.bat cpu      -> CPU-only PyTorch (no GPU required)

set "TORCH_BACKEND=%~1"
if "%TORCH_BACKEND%"=="" set "TORCH_BACKEND=cu124"

if not exist venv (
    python -m venv venv
)
call venv\Scripts\activate.bat

python -m pip install --upgrade pip

if /I "%TORCH_BACKEND%"=="cpu" (
    echo Installing CPU-only PyTorch...
    pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cpu
) else (
    echo Installing PyTorch for %TORCH_BACKEND%...
    pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/%TORCH_BACKEND%
)

if errorlevel 1 (
    echo Failed to install PyTorch. Check your Python version ^(64-bit Python 3.10-3.12 recommended^) and backend ^(%TORCH_BACKEND%^).
    exit /b 1
)

pip install -r .\requirements.txt
if errorlevel 1 (
    echo Failed to install requirements.
    exit /b 1
)

echo Launching XTTS Fine-tune WebUI v2 on http://127.0.0.1:5003 ...
python xtts_demo.py --open
