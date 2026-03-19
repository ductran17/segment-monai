@echo off
echo ========================================
echo Reinstall PyTorch with GPU Support
echo ========================================
echo.
echo This will reinstall PyTorch with CUDA support
echo.

echo Activating virtual environment...
call venv-local\Scripts\activate.bat

echo.
echo Step 1: Uninstalling current PyTorch...
pip uninstall -y torch torchvision torchaudio

echo.
echo Step 2: Clearing pip cache...
pip cache purge

echo.
echo Step 3: Installing PyTorch with CUDA 12.1...
echo (If you have a different CUDA version, edit this file)
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu121

echo.
echo ========================================
echo Testing PyTorch Installation
echo ========================================
python -c "import torch; print(f'\nPyTorch version: {torch.__version__}'); print(f'CUDA available: {torch.cuda.is_available()}'); print(f'CUDA version: {torch.version.cuda}' if torch.cuda.is_available() else 'No CUDA'); print('\nSuccess! PyTorch is working.')"

echo.
echo ========================================
echo Installation Complete!
echo ========================================
echo.
echo If you see CUDA available: True, GPU support is working!
echo If you see an error, please install Visual C++ Redistributable:
echo https://aka.ms/vs/17/release/vc_redist.x64.exe
echo.
pause
