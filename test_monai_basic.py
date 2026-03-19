import sys
import os

print("Script started", flush=True)
print(f"Python: {sys.version}", flush=True)
print(f"Working directory: {os.getcwd()}", flush=True)

try:
    print("\nAbout to import monai...", flush=True)
    import monai
    print(f"MONAI imported successfully!", flush=True)
    print(f"MONAI version: {monai.__version__}", flush=True)
    print(f"MONAI file: {monai.__file__}", flush=True)
except SystemExit as e:
    print(f"SystemExit caught: {e}", flush=True)
    sys.exit(1)
except Exception as e:
    print(f"Exception caught: {e}", flush=True)
    import traceback
    traceback.print_exc()
    sys.exit(1)
except:
    print(f"Unknown exception caught", flush=True)
    import traceback
    traceback.print_exc()
    sys.exit(1)

print("\nScript completed successfully!", flush=True)
