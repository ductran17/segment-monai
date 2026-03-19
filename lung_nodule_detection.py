import torch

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

# from configs import *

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
a_min=-1024.0
a_max=300.0
b_min=0.0
b_max=1.0
clip=True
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
    network = torch.jit.load(model_path, map_location=device)
    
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
    
    return detector

if __name__ == "__main__":
    import numpy as np
    from pathlib import Path

    from monai.data import Dataset, DataLoader
    from monai.data.utils import no_collation

    # Your paths
    model_path = "weights/dt_model.ts"
    input_folder = Path(r"F:\Workspace\JOB\Data\Master\UET\Cac van de khoa hoc may tinh hien dai\MTN\nifti_output")

    # Find all .nii.gz files
    nifti_paths = list(input_folder.glob("*.nii.gz"))
    print(f"Found {len(nifti_paths)} .nii.gz files")
    for p in nifti_paths:
        print(f"  - {p.name}")

    detector = build_detector(
        model_path=model_path,
        device=device,
    )

    preprocess = build_preprocess()
    postprocess = build_postprocess()

    data = [{"image": str(nifti_path), "nifti_path": str(nifti_path)} for nifti_path in nifti_paths]
    ds = Dataset(data=data, transform=preprocess)
    dl = DataLoader(ds, batch_size=1, shuffle=False, num_workers=0, collate_fn=no_collation)
    
    all_results = []

    for idx, item in enumerate(dl):
        item = item[0]
        nifti_path = item["nifti_path"]
        filename = Path(nifti_path).name

        print(f"\n[{idx+1}/{len(nifti_paths)}] Processing: {filename}")

        image_4d = item["image"].to(device)
        if image_4d.dim() == 4:
            image_for_detector = image_4d.unsqueeze(0)
        else:
            image_for_detector = image_4d

        with torch.no_grad():
            if device == "cuda":
                with torch.amp.autocast(device_type="cuda", enabled=True, dtype=torch.float16):
                    out = detector(image_for_detector, use_inferer=True)
            else:
                out = detector(image_for_detector, use_inferer=True)

        out0 = out[0]
        boxes = out0["box"] if "box" in out0 else out0.get("boxes")
        labels = out0["label"] if "label" in out0 else out0.get("labels")
        scores = out0["label_scores"] if "label_scores" in out0 else out0.get("scores")

        boxes = boxes.detach().cpu().numpy() if torch.is_tensor(boxes) else np.asarray(boxes)
        labels = labels.detach().cpu().numpy() if torch.is_tensor(labels) else np.asarray(labels)
        scores = scores.detach().cpu().numpy() if torch.is_tensor(scores) else np.asarray(scores)

        postprocess = build_postprocess()
        pred = {"box": boxes, "label": labels, "label_scores": scores}
        to_post = {"pred": pred, "image": image_4d}
        post_in = {**to_post["pred"], "image": to_post["image"]}
        post_out = postprocess(post_in)

        if score_keep is not None and len(post_out["label_scores"]) > 0:
            keep = post_out["label_scores"] >= float(score_keep)
            filtered_boxes = np.asarray(post_out["box"])[keep]
            filtered_scores = np.asarray(post_out["label_scores"])[keep]

            result = {
                "file": filename,
                "num_nodules": len(filtered_boxes),
                "boxes": filtered_boxes.tolist(),
                "scores": filtered_scores.tolist()
            }

            print(f"  Found {len(filtered_boxes)} nodules (score >= {score_keep})")
            for i, (box, score) in enumerate(zip(filtered_boxes, filtered_scores)):
                print(f"    Nodule {i+1}: score={score:.3f}")
        else:
            result = {"file": filename, "num_nodules": 0, "boxes": [], "scores": []}
            print(f"  No nodules detected")

        all_results.append(result)

    # Save results
    print("\n" + "="*80)
    print("Saving results...")
    with open("detection_results.txt", 'w') as f:
        f.write("Lung Nodule Detection Results\n")
        f.write("="*80 + "\n\n")

        for result in all_results:
            f.write(f"File: {result['file']}\n")
            f.write(f"Nodules detected: {result['num_nodules']}\n")

            if result['num_nodules'] > 0:
                for i, (box, score) in enumerate(zip(result['boxes'], result['scores'])):
                    f.write(f"  Nodule {i+1}: score={score:.3f}, box={box}\n")
            f.write("\n")

    print("Results saved to: detection_results.txt")
    print("Done!")