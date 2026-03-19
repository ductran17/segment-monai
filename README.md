# Lung Nodule Detection

This project uses MONAI's RetinaNet detector to identify lung nodules in CT scans (.nii.gz format).

## Overview

The system processes 3D medical images and detects lung nodules with bounding boxes and confidence scores.

### Key Features
- 3D object detection using RetinaNet architecture
- Sliding window inference for large volumes
- Automatic preprocessing (orientation, spacing, intensity normalization)
- World coordinate conversion for clinical use

## Setup

1. Install dependencies:
```bash
pip install -r requirements.txt
```

2. Ensure the model file exists at `weights/dt_model.ts`

## Usage

### Quick Start

Run detection on all .nii.gz files in the input folder:

```bash
python run_detection.py
```

The script will:
- Process all .nii.gz files in `F:\Workspace\JOB\Data\Master\UET\Cac van de khoa hoc may tinh hien dai\MTN\nifti_output`
- Detect lung nodules with confidence > 0.3
- Save results to `detection_results.txt`

### Configuration

Edit these variables in `run_detection.py`:

```python
INPUT_FOLDER = r"path/to/your/nifti/files"  # Input directory
MODEL_PATH = r"weights/dt_model.ts"          # Model path
OUTPUT_FILE = "detection_results.txt"        # Output file
score_keep = 0.3                              # Minimum confidence score
```

### Detection Parameters

- **Patch size**: 512×512×192 (for sliding window)
- **Overlap**: 0.25 (25% overlap between patches)
- **Score threshold**: 0.3 (minimum confidence)
- **NMS threshold**: 0.22 (non-maximum suppression)

## Output Format

Results are saved in a text file with:
- Filename
- Number of nodules detected
- For each nodule:
  - Confidence score
  - Bounding box in world coordinates [center_x, center_y, center_z, width, height, depth]

Example:
```
File: 5.3_LONG_NGUC_tiem_thuoc_2_thi_4.nii.gz
Nodules detected: 2
  Nodule 1: score=0.856, box=[123.4, 234.5, 345.6, 10.2, 12.3, 8.4]
  Nodule 2: score=0.723, box=[156.7, 267.8, 378.9, 8.9, 9.1, 7.2]
```

## Technical Details

### Preprocessing Pipeline
1. Load .nii.gz with ITK reader
2. Ensure channel-first format
3. Orient to RAS coordinate system
4. Resample to spacing: [0.703125, 0.703125, 1.25] mm
5. Normalize intensity: HU [-1024, 300] → [0, 1]

### Detection Pipeline
1. Sliding window inference
2. Anchor-based detection (3 scales, 3 aspect ratios)
3. Non-maximum suppression
4. Score filtering

### Postprocessing
1. Clip boxes to image boundaries
2. Transform to world coordinates
3. Convert box format to center-width-height-depth

## Files

- `lung_nodule_detection.py` - Original detection script
- `run_detection.py` - Runnable script for batch processing
- `weights/dt_model.ts` - Pre-trained TorchScript model
- `requirements.txt` - Python dependencies

## Troubleshooting

**Out of memory error:**
- Reduce `sw_batch_size` in configuration
- Use CPU instead of GPU (slower but uses less memory)

**No detections:**
- Lower `score_keep` threshold
- Check if input images are CT scans in proper format

**Model not found:**
- Ensure `weights/dt_model.ts` exists
- Check file path in configuration
