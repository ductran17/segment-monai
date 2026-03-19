print("Testing imports...")

try:
    print("1. Importing torch...")
    import torch
    print("   ✓ torch")
except Exception as e:
    print(f"   ✗ torch: {e}")
    exit(1)

try:
    print("2. Importing numpy...")
    import numpy as np
    print("   ✓ numpy")
except Exception as e:
    print(f"   ✗ numpy: {e}")
    exit(1)

try:
    print("3. Importing MONAI detection networks...")
    from monai.apps.detection.networks.retinanet_detector import RetinaNetDetector
    print("   ✓ RetinaNetDetector")
except Exception as e:
    print(f"   ✗ RetinaNetDetector: {e}")
    import traceback
    traceback.print_exc()
    exit(1)

try:
    print("4. Importing MONAI anchor utils...")
    from monai.apps.detection.utils.anchor_utils import AnchorGeneratorWithAnchorShape
    print("   ✓ AnchorGeneratorWithAnchorShape")
except Exception as e:
    print(f"   ✗ AnchorGeneratorWithAnchorShape: {e}")
    import traceback
    traceback.print_exc()
    exit(1)

try:
    print("5. Importing MONAI transforms...")
    from monai.transforms import (
        Compose,
        LoadImaged,
        EnsureChannelFirstd,
        Orientationd,
        Spacingd,
        ScaleIntensityRanged,
        EnsureTyped,
        DeleteItemsd,
    )
    print("   ✓ MONAI transforms")
except Exception as e:
    print(f"   ✗ MONAI transforms: {e}")
    import traceback
    traceback.print_exc()
    exit(1)

try:
    print("6. Importing MONAI detection transforms...")
    from monai.apps.detection.transforms.dictionary import (
        ClipBoxToImaged,
        AffineBoxToWorldCoordinated,
        ConvertBoxModed,
    )
    print("   ✓ MONAI detection transforms")
except Exception as e:
    print(f"   ✗ MONAI detection transforms: {e}")
    import traceback
    traceback.print_exc()
    exit(1)

try:
    print("7. Importing MONAI data...")
    from monai.data import Dataset, DataLoader
    from monai.data.utils import no_collation
    print("   ✓ MONAI data")
except Exception as e:
    print(f"   ✗ MONAI data: {e}")
    import traceback
    traceback.print_exc()
    exit(1)

print("\n✓ ALL IMPORTS SUCCESSFUL!")
print("\nNow testing if script can reach main block...")

if __name__ == "__main__":
    print("✓ Main block reached!")
