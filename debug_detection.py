print("="*80)
print("STEP 1: Starting script")
print("="*80)

try:
    print("\nSTEP 2: Importing libraries...")
    import torch
    import numpy as np
    import os
    import sys
    from pathlib import Path
    print("  OK: Basic imports")

    from monai.apps.detection.networks.retinanet_detector import RetinaNetDetector
    from monai.apps.detection.utils.anchor_utils import AnchorGeneratorWithAnchorShape
    print("  OK: MONAI detection imports")

    from monai.transforms import (
        Compose, LoadImaged, EnsureChannelFirstd, Orientationd,
        Spacingd, ScaleIntensityRanged, EnsureTyped, DeleteItemsd,
    )
    print("  OK: MONAI transforms")

    from monai.apps.detection.transforms.dictionary import (
        ClipBoxToImaged, AffineBoxToWorldCoordinated, ConvertBoxModed,
    )
    print("  OK: MONAI detection transforms")

    from monai.data import Dataset, DataLoader
    from monai.data.utils import no_collation
    print("  OK: MONAI data")

except Exception as e:
    print(f"\nERROR during imports: {e}")
    import traceback
    traceback.print_exc()
    sys.exit(1)

print("\nSTEP 3: Checking configuration...")
device = "cpu" if not torch.cuda.is_available() else "cuda"
print(f"  Device: {device}")
print(f"  PyTorch: {torch.__version__}")
print(f"  CUDA available: {torch.cuda.is_available()}")

INPUT_FOLDER = r"F:\Workspace\JOB\Data\Master\UET\Cac van de khoa hoc may tinh hien dai\MTN\nifti_output"
MODEL_PATH = r"weights/dt_model.ts"

print(f"\nSTEP 4: Checking paths...")
print(f"  Model path: {MODEL_PATH}")
print(f"  Exists: {os.path.exists(MODEL_PATH)}")
print(f"  Input folder: {INPUT_FOLDER}")
print(f"  Exists: {os.path.exists(INPUT_FOLDER)}")

if not os.path.exists(MODEL_PATH):
    print("\nERROR: Model not found!")
    sys.exit(1)

if not os.path.exists(INPUT_FOLDER):
    print("\nERROR: Input folder not found!")
    sys.exit(1)

print("\nSTEP 5: Finding .nii.gz files...")
nifti_folder = Path(INPUT_FOLDER)
nifti_files = list(nifti_folder.glob("*.nii.gz"))
print(f"  Found {len(nifti_files)} files:")
for f in nifti_files:
    print(f"    - {f.name}")

if not nifti_files:
    print("\nERROR: No .nii.gz files found!")
    sys.exit(1)

print("\nSTEP 6: Loading model...")
try:
    network = torch.jit.load(MODEL_PATH, map_location=device)
    print("  OK: Model loaded")
except Exception as e:
    print(f"\nERROR loading model: {e}")
    import traceback
    traceback.print_exc()
    sys.exit(1)

print("\nSTEP 7: Building detector...")
try:
    anchor_generator = AnchorGeneratorWithAnchorShape(
        feature_map_scales=[1, 2, 4],
        base_anchor_shapes=[[6, 8, 4], [8, 6, 5], [10, 10, 6]],
    )
    detector = RetinaNetDetector(
        network=network,
        anchor_generator=anchor_generator,
        spatial_dims=3,
        num_classes=1,
        size_divisible=[16, 16, 8],
    )
    detector.set_target_keys(box_key="box", label_key="label")
    detector.set_box_selector_parameters(
        score_thresh=0.02,
        topk_candidates_per_level=1000,
        nms_thresh=0.22,
        detections_per_img=300,
    )
    detector.set_sliding_window_inferer(
        roi_size=[512, 512, 192],
        overlap=0.25,
        sw_batch_size=1,
        mode="constant",
        device=device,
    )
    detector.eval()
    print("  OK: Detector ready")
except Exception as e:
    print(f"\nERROR building detector: {e}")
    import traceback
    traceback.print_exc()
    sys.exit(1)

print("\nSTEP 8: Building preprocessing...")
try:
    preprocess = Compose([
        LoadImaged(keys=["image"], reader="itkreader", affine_lps_to_ras=True),
        EnsureChannelFirstd(keys=["image"]),
        Orientationd(keys=["image"], axcodes="RAS", labels=(("L", "R"), ("P", "A"), ("I", "S"))),
        Spacingd(keys=["image"], pixdim=[0.703125, 0.703125, 1.25], mode="bilinear", padding_mode="border"),
        ScaleIntensityRanged(keys=["image"], a_min=-1024.0, a_max=300.0, b_min=0.0, b_max=1.0, clip=True),
        EnsureTyped(keys=["image"]),
    ])
    print("  OK: Preprocessing pipeline ready")
except Exception as e:
    print(f"\nERROR building preprocessing: {e}")
    import traceback
    traceback.print_exc()
    sys.exit(1)

print("\nSTEP 9: Preparing dataset...")
try:
    data = [{"image": str(p), "nifti_path": str(p)} for p in nifti_files]
    ds = Dataset(data=data, transform=preprocess)
    dl = DataLoader(ds, batch_size=1, shuffle=False, num_workers=0, collate_fn=no_collation)
    print("  OK: Dataset ready")
except Exception as e:
    print(f"\nERROR preparing dataset: {e}")
    import traceback
    traceback.print_exc()
    sys.exit(1)

print("\nSTEP 10: Processing files...")
all_results = []

for idx, item in enumerate(dl):
    try:
        item = item[0]
        filename = Path(item["nifti_path"]).name
        print(f"\n  [{idx+1}/{len(nifti_files)}] Processing: {filename}")

        image_4d = item["image"].to(device)
        print(f"    Image shape: {image_4d.shape}")

        if image_4d.dim() == 4:
            image_for_detector = image_4d.unsqueeze(0)
        else:
            image_for_detector = image_4d

        print(f"    Running detection (this may take a while)...")
        with torch.no_grad():
            if device == "cuda":
                with torch.amp.autocast(device_type="cuda", enabled=True, dtype=torch.float16):
                    out = detector(image_for_detector, use_inferer=True)
            else:
                out = detector(image_for_detector, use_inferer=True)

        print(f"    Detection complete!")

        out0 = out[0]
        boxes = out0.get("box", out0.get("boxes"))
        scores = out0.get("label_scores", out0.get("scores"))

        boxes = boxes.detach().cpu().numpy() if torch.is_tensor(boxes) else np.asarray(boxes)
        scores = scores.detach().cpu().numpy() if torch.is_tensor(scores) else np.asarray(scores)

        # Filter by score
        if len(scores) > 0:
            keep = scores >= 0.3
            filtered_boxes = boxes[keep]
            filtered_scores = scores[keep]

            result = {
                "file": filename,
                "num_nodules": len(filtered_boxes),
                "boxes": filtered_boxes.tolist(),
                "scores": filtered_scores.tolist()
            }

            print(f"    Found {len(filtered_boxes)} nodules (score >= 0.3)")
            if len(filtered_boxes) > 0:
                for i, (box, score) in enumerate(zip(filtered_boxes, filtered_scores)):
                    print(f"      Nodule {i+1}: score={score:.3f}")
        else:
            result = {"file": filename, "num_nodules": 0, "boxes": [], "scores": []}
            print(f"    No detections")

        all_results.append(result)

    except Exception as e:
        print(f"\n    ERROR processing {filename}: {e}")
        import traceback
        traceback.print_exc()
        all_results.append({"file": filename, "num_nodules": 0, "boxes": [], "scores": [], "error": str(e)})

print("\n" + "="*80)
print("STEP 11: Saving results...")
print("="*80)

try:
    output_file = "detection_results.txt"
    with open(output_file, 'w') as f:
        f.write("Lung Nodule Detection Results\n")
        f.write("="*80 + "\n\n")

        for result in all_results:
            f.write(f"File: {result['file']}\n")
            f.write(f"Nodules detected: {result['num_nodules']}\n")

            if 'error' in result:
                f.write(f"  ERROR: {result['error']}\n")
            elif result['num_nodules'] > 0:
                for i, (box, score) in enumerate(zip(result['boxes'], result['scores'])):
                    f.write(f"  Nodule {i+1}: score={score:.3f}, box={box}\n")
            f.write("\n")

    print(f"  Results saved to: {os.path.abspath(output_file)}")
    print("\nDONE!")

except Exception as e:
    print(f"\nERROR saving results: {e}")
    import traceback
    traceback.print_exc()
    sys.exit(1)
