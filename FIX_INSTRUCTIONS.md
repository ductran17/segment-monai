# Fix PyTorch DLL Error (Keep GPU Support)

## Error
```
OSError: [WinError 1114] A dynamic link library (DLL) initialization routine failed.
Error loading "c10.dll" or one of its dependencies.
```

## Solution 1: Install Visual C++ Redistributable (RECOMMENDED - Keeps GPU)

This is the most common cause and easiest fix.

### Download and Install:
1. Download Microsoft Visual C++ Redistributable:
   - **Latest (2015-2022)**: https://aka.ms/vs/17/release/vc_redist.x64.exe

2. Run the installer
3. Restart your computer
4. Try running the script again

## Solution 2: Reinstall PyTorch with CUDA (If Solution 1 doesn't work)

### Check your CUDA version first:
```powershell
nvidia-smi
```

### For CUDA 11.8:
```powershell
venv-local\Scripts\activate
pip uninstall torch torchvision torchaudio
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu118
```

### For CUDA 12.1:
```powershell
venv-local\Scripts\activate
pip uninstall torch torchvision torchaudio
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu121
```

### For CUDA 12.4+:
```powershell
venv-local\Scripts\activate
pip uninstall torch torchvision torchaudio
pip install torch torchvision torchaudio
```

## Solution 3: Test PyTorch Installation

After installing the redistributable, test PyTorch:

```powershell
venv-local\Scripts\activate
python -c "import torch; print(f'PyTorch: {torch.__version__}'); print(f'CUDA: {torch.cuda.is_available()}')"
```

## Solution 4: Use CPU Temporarily (Last Resort)

If you need to run immediately and can't install redistributable:

Edit `run_detection.py` line 24:
```python
device = "cpu"  # Force CPU mode
```

Note: This will be slower but will work without fixing the DLL error.

## Quick Fix Script

Run this to reinstall PyTorch with GPU support:
```powershell
venv-local\Scripts\activate
pip uninstall -y torch torchvision torchaudio
pip cache purge
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu121
```

## Why This Happens

PyTorch depends on Microsoft Visual C++ runtime libraries. The error means:
1. Missing Visual C++ Redistributable (most common)
2. Corrupted PyTorch installation
3. Incompatible CUDA version

## After Fixing

Once fixed, run:
```powershell
python run_detection.py
```

The script will automatically use GPU if available!
