# FailScope CV

FailScope CV is a computer vision reliability testing dashboard. It checks whether an object detection model continues working when video quality becomes bad because of blur, low light, glare, occlusion, camera shake, compression, sensor noise, or distance/resolution loss.

## Run

```bash
streamlit run app.py
```

## Main Features

- Upload video
- Run YOLO baseline detection
- Apply visual stress conditions
- Run YOLO again on stressed frames
- Match baseline vs stressed detections using IoU
- Calculate survival rate, failure rate, confidence drop, robustness score
- Calculate baseline quality using expected objects per sampled frame
- Generate recommendations
- Save failure images
- Download CSV/TXT/ZIP reports
- Results stay visible after downloading reports

## Important Testing Note

If you want to test a weak/bad model properly, set **Expected objects per sampled frame** in the sidebar.

Example:

- If every sampled frame should contain 1 person, set it to `1`.
- If every sampled frame should contain 3 visible vehicles, set it to `3`.
- If you set it to `0`, FailScope uses robustness-only scoring and can only evaluate objects the model already detected.

This matters because a bad model can look stable if it misses objects both before and after stress. The baseline quality gate prevents that false high score.

## Generated Outputs

Files are saved inside:

```text
outputs/reports/
```

Main report files:

```text
failscope_baseline_detections.csv
failscope_stressed_detections.csv
failscope_match_results.csv
failscope_stress_summary.csv
failscope_baseline_quality.csv
failscope_recommendations.csv
failscope_reliability_report.txt
failscope_outputs.zip
```

Failure images are saved inside:

```text
outputs/failures/
```

## How To Expose Weak Models

Use these settings:

```text
Testing strength preset: Hard or Extreme
Maximum stress level: 3
Expected objects per sampled frame: correct visible object count
Survival confidence threshold: 0.50 or 0.60
```

Then compare results across models:

```text
yolov8n.pt
yolov8s.pt
custom_model.pt
```

Place custom `.pt` files in the project folder and type the file name in the YOLO model path field.
