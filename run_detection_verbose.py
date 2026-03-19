import torch
import numpy as np
import os
import sys
import traceback
from pathlib import Path

from monai.apps.detection.networks.retinanet_detector import RetinaNetDetector
from monai.apps.detection.utils.anchor_utils import AnchorGeneratorWithAnchorShape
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

from monai.apps.detection.transforms.dictionary import (
    ClipBoxToImaged,
    AffineBoxToWorldCoordinated,
    ConvertBoxModed,
)

from monai.data import Dataset, DataLoader
from monai.data.utils import no_collation

# Configuration
device = "cpu" if not torch.cuda.is_available() else "cuda"

# Detector configs
dt_model_path = "weights/dt_model.ts"
spatial_dims = 3
num_classes = 1
size_divisible = [16, 16, 8]
infer_patch_size = [512, 512, 192]
feature_map_scales = [1, 2, 4]
base_anchor_shapes = [
    [6, 8, 4],
    [8, 6, 5],
    [10, 10, 6],
]
box_key = "box"
label_key = "label"
score_thresh = 0.02
topk_candidates_per_level = 1000
nms_thresh = 0.22
detections_per_img = 300
overlap = 0.25
sw_batch_size = 1
mode = "constant"
pixdim = [0.703125, 0.703125, 1.25]
a_min = -1024.0
a_max = 300.0
b_min = 0.0
b_max = 1.0
clip = True
score_keep = 0.3


def build_preprocess(image_key="image"):
    keys = [image_key]
    transforms = [
        LoadImaged(keys=keys, reader="itkreader", affine_lps_to_ras=True),
        EnsureChannelFirstd(keys=keys),
        Orientationd(keys=keys, axcodes="RAS", labels=(("L", "R"), ("P", "A"), ("I", "S"))),
        Spacingd(keys=keys, pixdim=pixdim, mode="bilinear", padding_mode="border"),
        ScaleIntensityRanged(
            keys=keys,
            a_min=a_min, a_max=a_max,
            b_min=b_min, b_max=b_max,
            clip=clip
        ),
        EnsureTyped(keys=keys),
    ]
    return Compose(transforms)


def build_postprocess(image_key: str = "image", affine_lps_to_ras: bool = True):
    return Compose(
        [
            ClipBoxToImaged(
                box_keys="box",
                label_keys="label",
                box_ref_image_keys=image_key,
                remove_empty=True,
            ),
            AffineBoxToWorldCoordinated(
                box_keys="box",
                box_ref_image_keys=image_key,
                affine_lps_to_ras=affine_lps_to_ras,
            ),
            ConvertBoxModed(
                box_keys="box",
                src_mode="xyzxyz",
                dst_mode="cccwhd",
            ),
            DeleteItemsd(keys=[image_key]),
        ]
    )


def build_detector(model_path, device):
    print(f"[INFO] Loading model from: {model_path}")
    try:
        network = torch.jit.load(model_path, map_location=device)
        print(f"[SUCCESS] Model loaded successfully")
    except Exception as e:
        print(f"[ERROR] Failed to load model: {e}")
        raise

    anchor_generator = AnchorGeneratorWithAnchorShape(
        feature_map_scales=[1, 2, 4],
        base_anchor_shapes=[
            [6, 8, 4],
            [8, 6, 5],
            [10, 10, 6],
        ],
    )
    detector = RetinaNetDetector(
        network=network,
        anchor_generator=anchor_generator,
        spatial_dims=spatial_dims,
        num_classes=num_classes,
        size_divisible=size_divisible,
    )
    detector.set_target_keys(box_key="box", label_key="label")
    detector.set_box_selector_parameters(
        score_thresh=score_thresh,
        topk_candidates_per_level=topk_candidates_per_level,
        nms_thresh=nms_thresh,
        detections_per_img=detections_per_img,
    )
    detector.set_sliding_window_inferer(
        roi_size=infer_patch_size,
        overlap=overlap,
        sw_batch_size=sw_batch_size,
        mode=mode,
        device=device,
    )
    detector.eval()
    print(f"[INFO] Detector initialized on device: {device}")

    return detector


def run_detection(nifti_folder, model_path, output_file="results.txt"):
    """
    Run lung nodule detection on all .nii.gz files in a folder

    Args:
        nifti_folder: Path to folder containing .nii.gz files
        model_path: Path to the detector model
        output_file: Path to save results
    """
    print("="*80)
    print("LUNG NODULE DETECTION - VERBOSE MODE")
    print("="*80)
    print(f"Device: {device}")
    print(f"PyTorch version: {torch.__version__}")
    print(f"CUDA available: {torch.cuda.is_available()}")
    if torch.cuda.is_available():
        print(f"CUDA version: {torch.version.cuda}")
        print(f"GPU: {torch.cuda.get_device_name(0)}")
    print("="*80)
    print()

    # Find all .nii.gz files
    nifti_folder = Path(nifti_folder)
    nifti_files = list(nifti_folder.glob("*.nii.gz"))

    if not nifti_files:
        print(f"[ERROR] No .nii.gz files found in {nifti_folder}")
        return

    print(f"[INFO] Found {len(nifti_files)} .nii.gz files:")
    for f in nifti_files:
        print(f"  - {f.name}")
    print()

    # Build detector
    try:
        detector = build_detector(model_path=model_path, device=device)
    except Exception as e:
        print(f"[ERROR] Failed to build detector: {e}")
        traceback.print_exc()
        return

    print(f"[INFO] Building preprocessing pipeline...")
    preprocess = build_preprocess()
    print(f"[SUCCESS] Preprocessing pipeline ready")
    print()

    # Prepare data
    print(f"[INFO] Preparing dataset...")
    data = [{"image": str(nifti_path), "nifti_path": str(nifti_path)} for nifti_path in nifti_files]

    try:
        ds = Dataset(data=data, transform=preprocess)
        dl = DataLoader(ds, batch_size=1, shuffle=False, num_workers=0, collate_fn=no_collation)
        print(f"[SUCCESS] Dataset ready")
    except Exception as e:
        print(f"[ERROR] Failed to prepare dataset: {e}")
        traceback.print_exc()
        return

    # Process each file
    all_results = []
    file_count = 0

    for item in dl:
        file_count += 1
        try:
            item = item[0]
            nifti_path = item["nifti_path"]
            filename = Path(nifti_path).name

            print(f"\n[{file_count}/{len(nifti_files)}] Processing: {filename}")
            print("-" * 80)

            image_4d = item["image"].to(device)
            print(f"[INFO] Image shape: {image_4d.shape}")
            print(f"[INFO] Image device: {image_4d.device}")

            if image_4d.dim() == 4:
                image_for_detector = image_4d.unsqueeze(0)
            else:
                image_for_detector = image_4d

            print(f"[INFO] Running detection...")
            # Run detection
            with torch.no_grad():
                if device == "cuda":
                    with torch.amp.autocast(device_type="cuda", enabled=True, dtype=torch.float16):
                        out = detector(image_for_detector, use_inferer=True)
                else:
                    out = detector(image_for_detector, use_inferer=True)

            print(f"[SUCCESS] Detection complete")

            out0 = out[0]
            boxes = out0["box"] if "box" in out0 else out0.get("boxes")
            labels = out0["label"] if "label" in out0 else out0.get("labels")
            scores = out0["label_scores"] if "label_scores" in out0 else out0.get("scores")

            boxes = boxes.detach().cpu().numpy() if torch.is_tensor(boxes) else np.asarray(boxes)
            labels = labels.detach().cpu().numpy() if torch.is_tensor(labels) else np.asarray(labels)
            scores = scores.detach().cpu().numpy() if torch.is_tensor(scores) else np.asarray(scores)

            print(f"[INFO] Raw detections: {len(boxes)} boxes")

            # Postprocess
            print(f"[INFO] Postprocessing...")
            postprocess = build_postprocess()
            pred = {"box": boxes, "label": labels, "label_scores": scores}
            to_post = {"pred": pred, "image": image_4d}
            post_in = {**to_post["pred"], "image": to_post["image"]}
            post_out = postprocess(post_in)

            # Filter by score
            if score_keep is not None and len(post_out["label_scores"]) > 0:
                keep = post_out["label_scores"] >= float(score_keep)
                filtered_boxes = np.asarray(post_out["box"])[keep]
                filtered_scores = np.asarray(post_out["label_scores"])[keep]

                print(f"[INFO] Filtered detections: {len(filtered_boxes)} nodules (score >= {score_keep})")

                result = {
                    "file": filename,
                    "num_nodules": len(filtered_boxes),
                    "boxes": filtered_boxes.tolist(),
                    "scores": filtered_scores.tolist()
                }

                if len(filtered_boxes) > 0:
                    print(f"[RESULTS] Detected nodules:")
                    for i, (box, score) in enumerate(zip(filtered_boxes, filtered_scores)):
                        print(f"  Nodule {i+1}: score={score:.3f}, box={box}")
                else:
                    print(f"[INFO] No nodules detected above threshold")
            else:
                print(f"[INFO] No detections found")
                result = {
                    "file": filename,
                    "num_nodules": 0,
                    "boxes": [],
                    "scores": []
                }

            all_results.append(result)

        except Exception as e:
            print(f"[ERROR] Failed to process {filename}: {e}")
            traceback.print_exc()
            all_results.append({
                "file": filename,
                "num_nodules": 0,
                "boxes": [],
                "scores": [],
                "error": str(e)
            })

    # Save results
    print(f"\n{'='*80}")
    print("SUMMARY")
    print('='*80)

    try:
        with open(output_file, 'w') as f:
            f.write("Lung Nodule Detection Results\n")
            f.write("="*80 + "\n\n")

            for result in all_results:
                summary = f"File: {result['file']}\nNodules detected: {result['num_nodules']}\n"
                print(summary)
                f.write(summary)

                if 'error' in result:
                    error_msg = f"  ERROR: {result['error']}\n"
                    print(error_msg)
                    f.write(error_msg)
                elif result['num_nodules'] > 0:
                    for i, (box, score) in enumerate(zip(result['boxes'], result['scores'])):
                        detail = f"  Nodule {i+1}: score={score:.3f}, box={box}\n"
                        print(detail.strip())
                        f.write(detail)
                f.write("\n")

        print(f"\n[SUCCESS] Results saved to: {output_file}")
        print(f"[INFO] Full path: {os.path.abspath(output_file)}")

    except Exception as e:
        print(f"[ERROR] Failed to save results: {e}")
        traceback.print_exc()


if __name__ == "__main__":
    # Configuration
    INPUT_FOLDER = r"F:\Workspace\JOB\Data\Master\UET\Cac van de khoa hoc may tinh hien dai\MTN\nifti_output"
    MODEL_PATH = r"weights/dt_model.ts"
    OUTPUT_FILE = "detection_results.txt"

    # Check if model exists
    if not os.path.exists(MODEL_PATH):
        print(f"[ERROR] Model not found at {MODEL_PATH}")
        print(f"[INFO] Full path checked: {os.path.abspath(MODEL_PATH)}")
        print("Please ensure the model file exists in the weights/ directory")
        sys.exit(1)

    # Check if input folder exists
    if not os.path.exists(INPUT_FOLDER):
        print(f"[ERROR] Input folder not found: {INPUT_FOLDER}")
        sys.exit(1)

    # Run detection
    try:
        run_detection(
            nifti_folder=INPUT_FOLDER,
            model_path=MODEL_PATH,
            output_file=OUTPUT_FILE
        )
        print(f"\n[SUCCESS] Processing complete!")
    except Exception as e:
        print(f"\n[FATAL ERROR] Script failed: {e}")
        traceback.print_exc()
        sys.exit(1)
