import sys

print("Testing MONAI imports step by step...")

try:
    print("1. Importing monai...")
    import monai
    print(f"   OK - MONAI version: {monai.__version__}")
except Exception as e:
    print(f"   FAILED: {e}")
    sys.exit(1)

try:
    print("2. Importing monai.apps...")
    import monai.apps
    print("   OK")
except Exception as e:
    print(f"   FAILED: {e}")
    sys.exit(1)

try:
    print("3. Importing monai.apps.detection...")
    import monai.apps.detection
    print("   OK")
except Exception as e:
    print(f"   FAILED: {e}")
    sys.exit(1)

try:
    print("4. Importing monai.apps.detection.networks...")
    import monai.apps.detection.networks
    print("   OK")
except Exception as e:
    print(f"   FAILED: {e}")
    sys.exit(1)

try:
    print("5. Importing RetinaNetDetector...")
    from monai.apps.detection.networks.retinanet_detector import RetinaNetDetector
    print("   OK")
except Exception as e:
    print(f"   FAILED: {e}")
    import traceback
    traceback.print_exc()
    sys.exit(1)

try:
    print("6. Importing AnchorGeneratorWithAnchorShape...")
    from monai.apps.detection.utils.anchor_utils import AnchorGeneratorWithAnchorShape
    print("   OK")
except Exception as e:
    print(f"   FAILED: {e}")
    import traceback
    traceback.print_exc()
    sys.exit(1)

print("\nAll MONAI detection imports successful!")
print("Script completed normally.")
