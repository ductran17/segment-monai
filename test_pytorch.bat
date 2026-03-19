@echo off
echo ========================================
echo Testing PyTorch Installation
echo ========================================
echo.

call venv-local\Scripts\activate.bat

python -c "import torch; print('PyTorch version:', torch.__version__); print('CUDA available:', torch.cuda.is_available()); print('CUDA version:', torch.version.cuda if torch.cuda.is_available() else 'N/A'); print('GPU count:', torch.cuda.device_count() if torch.cuda.is_available() else 0); print('\nTest tensor creation:'); t = torch.rand(3,3); print(t)"

echo.
echo If you see errors, install Visual C++ Redistributable:
echo https://aka.ms/vs/17/release/vc_redist.x64.exe
echo.
pause
