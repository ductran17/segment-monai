import torch
import os
import sys

print("="*80)
print("MODEL LOADING TEST")
print("="*80)

# Configuration
MODEL_PATH = "weights/dt_model.ts"

print(f"\nPyTorch version: {torch.__version__}")
print(f"CUDA available: {torch.cuda.is_available()}")

device = "cpu" if not torch.cuda.is_available() else "cuda"
print(f"Using device: {device}")

# Check if model exists
print(f"\nChecking model path: {MODEL_PATH}")
if not os.path.exists(MODEL_PATH):
    print(f"ERROR: Model file does not exist!")
    print(f"Full path: {os.path.abspath(MODEL_PATH)}")
    sys.exit(1)
else:
    file_size = os.path.getsize(MODEL_PATH) / (1024 * 1024)  # MB
    print(f"✓ Model file exists ({file_size:.2f} MB)")

# Try to load the model
print(f"\nAttempting to load model...")
try:
    network = torch.jit.load(MODEL_PATH, map_location=device)
    print(f"✓ Model loaded successfully!")
    print(f"  Model type: {type(network)}")

    # Try to get model info
    try:
        print(f"\nModel structure:")
        print(network)
    except:
        print("  (Could not print model structure)")

    print(f"\n✓ SUCCESS - Model is ready to use!")

except Exception as e:
    print(f"✗ ERROR loading model: {e}")
    import traceback
    traceback.print_exc()
    sys.exit(1)
