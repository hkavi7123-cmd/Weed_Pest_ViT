"""
Automated Verification Suite for Prediction History, Downloadable Reports,
and Low-Confidence Uncertainty Warnings.
Tests:
  1. format_prediction_record() structure and schema integrity.
  2. generate_csv_report() CSV export and pandas round-trip parsing.
  3. generate_text_report() confident vs uncertain warning thresholding.
  4. Configurable low-confidence warning threshold behavior.
  5. End-to-end model inference + history record formatting + report export.
"""

import sys
import io
from pathlib import Path
from datetime import datetime
import pandas as pd
from PIL import Image

# Ensure UTF-8 output on Windows
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

PROJECT_ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(PROJECT_ROOT))

# Import target functions from app
from app import (
    format_prediction_record,
    generate_csv_report,
    generate_text_report,
    load_weed_model,
    load_pest_model,
    get_weed_transform,
    get_pest_transform,
    predict,
)


def test_format_prediction_record():
    print("----------------------------------------------------------------------")
    print("1. TESTING PREDICTION RECORD SCHEMA & INTEGRITY")
    print("----------------------------------------------------------------------")
    record = format_prediction_record(
        task="Weed Classification",
        filename="test_image_sample.jpg",
        top_class_raw="0.Kena_(Commplina_benghalensio)",
        common_name="Benghal Dayflower (Kena)",
        scientific_name="Commelina benghalensis",
        confidence=0.9452,
        inference_mode="Optimized TorchScript Model",
        latency_ms=7.84,
        top_k_candidates=[("Benghal Dayflower (Kena)", 0.9452), ("Nut Grass", 0.0321)]
    )

    required_keys = [
        "timestamp", "task", "filename", "predicted_common_name",
        "predicted_scientific_name", "raw_class_code", "confidence_pct",
        "inference_mode", "latency_ms", "top_candidates"
    ]
    for key in required_keys:
        assert key in record, f"Missing key '{key}' in prediction record"

    assert record["confidence_pct"] == 94.52, f"Unexpected confidence_pct: {record['confidence_pct']}"
    assert record["latency_ms"] == 7.84, f"Unexpected latency_ms: {record['latency_ms']}"
    assert len(record["top_candidates"]) == 2, "Unexpected top_candidates length"
    
    # Verify no personal information keys
    disallowed_keys = ["user", "username", "ip", "location", "email", "author"]
    for d_key in disallowed_keys:
        assert d_key not in record, f"Personal data key '{d_key}' detected in record"

    print("  [OK] format_prediction_record schema verified with all required metadata.")


def test_generate_csv_report():
    print("----------------------------------------------------------------------")
    print("2. TESTING CSV REPORT GENERATION & PANDAS COMPATIBILITY")
    print("----------------------------------------------------------------------")
    # 2.1 Empty history test
    empty_csv = generate_csv_report([])
    assert "timestamp,task,filename" in empty_csv, "Empty CSV missing header"
    print("  [OK] Empty history CSV handled gracefully.")

    # 2.2 Populated history test
    r1 = format_prediction_record(
        task="Weed Classification",
        filename="sample_kena.jpg",
        top_class_raw="0.Kena_(Commplina_benghalensio)",
        common_name="Benghal Dayflower (Kena)",
        scientific_name="Commelina benghalensis",
        confidence=0.9850,
        inference_mode="Optimized TorchScript Model",
        latency_ms=5.42
    )
    r2 = format_prediction_record(
        task="Pest Classification",
        filename="sample_pest_10.jpg",
        top_class_raw="class_10",
        common_name="Rice Water Weevil",
        scientific_name="Lissorhoptrus oryzophilus",
        confidence=0.5230,
        inference_mode="Original PyTorch Model",
        latency_ms=16.85
    )

    history = [r1, r2]
    csv_str = generate_csv_report(history)
    assert len(csv_str) > 0, "generate_csv_report returned empty string"

    # Verify round-trip parsing with pandas
    df = pd.read_csv(io.StringIO(csv_str))
    assert len(df) == 2, f"Expected 2 rows in parsed CSV, got {len(df)}"
    assert list(df["task"]) == ["Weed Classification", "Pest Classification"]
    assert list(df["confidence_pct"]) == [98.50, 52.30]
    assert list(df["latency_ms"]) == [5.42, 16.85]
    print(f"  [OK] CSV report successfully generated and parsed by pandas ({len(df)} records).")


def test_generate_text_report_and_warnings():
    print("----------------------------------------------------------------------")
    print("3. TESTING DOWNLOADABLE TEXT REPORT & LOW-CONFIDENCE WARNINGS")
    print("----------------------------------------------------------------------")
    threshold = 60.0

    # 3.1 Confident sample (> 60%)
    high_conf_record = format_prediction_record(
        task="Weed Classification",
        filename="high_conf_weed.jpg",
        top_class_raw="0.Kena",
        common_name="Benghal Dayflower (Kena)",
        scientific_name="Commelina benghalensis",
        confidence=0.8920,
        inference_mode="Optimized TorchScript Model",
        latency_ms=6.12,
        top_k_candidates=[("Benghal Dayflower", 0.8920), ("Nut Grass", 0.0540)]
    )
    txt_high = generate_text_report(high_conf_record, confidence_threshold=threshold)
    assert "AGRICULTURAL EDGE AI DIAGNOSTIC REPORT" in txt_high
    assert "Confidence Status:      CONFIDENT" in txt_high
    assert "LOW-CONFIDENCE WARNING & ADVISORY" not in txt_high, "False warning in confident report"
    assert "DISCLAIMER" in txt_high
    print("  [OK] Confident report correctly formatted without false warnings.")

    # 3.2 Low-confidence sample (< 60%)
    low_conf_record = format_prediction_record(
        task="Pest Classification",
        filename="uncertain_pest.jpg",
        top_class_raw="class_45",
        common_name="Stem Borer",
        scientific_name="Chilo suppressalis",
        confidence=0.4215,
        inference_mode="Original PyTorch Model",
        latency_ms=17.20,
        top_k_candidates=[("Stem Borer", 0.4215), ("Rice Leaf Roller", 0.3120)]
    )
    txt_low = generate_text_report(low_conf_record, confidence_threshold=threshold)
    assert "AGRICULTURAL EDGE AI DIAGNOSTIC REPORT" in txt_low
    assert "Confidence Status:      UNCERTAIN" in txt_low
    assert "LOW-CONFIDENCE WARNING & ADVISORY" in txt_low, "Expected warning missing in uncertain report"
    assert "WARNING: The model's confidence (42.15%) is below your configured" in txt_low
    assert "agronomic guarantee" in txt_low.lower()
    print("  [OK] Low-confidence report correctly triggers uncertainty warning and advisory.")

    # 3.3 Dynamic threshold adjustment test
    # With threshold at 40%, 42.15% should be confident
    txt_low_custom_thresh = generate_text_report(low_conf_record, confidence_threshold=40.0)
    assert "Confidence Status:      CONFIDENT" in txt_low_custom_thresh
    # With threshold at 95%, 89.20% should be uncertain
    txt_high_custom_thresh = generate_text_report(high_conf_record, confidence_threshold=95.0)
    assert "Confidence Status:      UNCERTAIN" in txt_high_custom_thresh
    print("  [OK] Dynamic threshold adjustment verified across multiple confidence levels.")


def test_end_to_end_prediction_with_reports():
    print("----------------------------------------------------------------------")
    print("4. END-TO-END INFERENCE, HISTORY RECORDING & EXPORT TEST")
    print("----------------------------------------------------------------------")
    # Load actual test sample from processed directory
    weed_dir = PROJECT_ROOT / "data" / "processed" / "weed" / "test"
    sample_files = list(weed_dir.glob("*/*.png")) + list(weed_dir.glob("*/*.jpg"))
    assert len(sample_files) > 0, "No sample images found in weed test directory"

    sample_path = sample_files[0]
    img = Image.open(sample_path)
    print(f"  Sample Image: {sample_path.name} ({img.size[0]}x{img.size[1]} px)")

    # Test with Optimized TorchScript Model
    model, classes, meta = load_weed_model("Optimized TorchScript Model")
    transform = get_weed_transform()
    preds, latency = predict(img, model, transform, classes, top_k=5)
    
    top_c, top_p = preds[0]
    print(f"  Prediction: {top_c} ({top_p*100:.2f}%) in {latency:.2f} ms")

    # Format history record
    record = format_prediction_record(
        task="Weed Classification",
        filename=sample_path.name,
        top_class_raw=top_c,
        common_name=top_c.split("_")[0],
        scientific_name="Test Species",
        confidence=top_p,
        inference_mode="Optimized TorchScript Model",
        latency_ms=latency,
        top_k_candidates=[(lbl, p) for lbl, p in preds]
    )

    # Test CSV export
    csv_res = generate_csv_report([record])
    assert sample_path.name in csv_res
    print("  [OK] End-to-end prediction exported to CSV successfully.")

    # Test TXT report export
    txt_res = generate_text_report(record, confidence_threshold=60.0)
    assert sample_path.name in txt_res
    assert "PREDICTION SUMMARY" in txt_res
    print("  [OK] End-to-end prediction exported to TXT report successfully.")


if __name__ == "__main__":
    print("======================================================================")
    print("  VERIFYING PREDICTION HISTORY & DOWNLOADABLE REPORTS")
    print("======================================================================")
    test_format_prediction_record()
    test_generate_csv_report()
    test_generate_text_report_and_warnings()
    test_end_to_end_prediction_with_reports()
    print("======================================================================")
    print("  ALL HISTORY & REPORT TESTS PASSED SUCCESSFULLY!")
    print("======================================================================")
