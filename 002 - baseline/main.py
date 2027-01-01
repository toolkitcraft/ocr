
# the step2: read every crop wtih the ready-made OCR model, before anything fine-tuning
# define based on model-ai cct_s_v2_global.onnx; can collection from fast-ocr-plate

import csv
from pathlib import Path

from fast_plate_ocr import LicensePlateRecognizer

from compare_003 import compare
from read_plate_002 import read_plate

# Settings
PROJECT = Path(__file__).resolve().parent.parent
DATA_FOLDER = PROJECT / "data"
MODEL_FILE = PROJECT / "models/cct_s_v2_global.onnx"
CONFIG_FILE = PROJECT / "models/cct_s_v2_global_plate_config.yaml"


""""
    Recommand confidance thresholds:
    Confidance          Classification              Action
    95-100%             Hight                       Accept candidate
    85-94%              Good                        Accept, but monitor
    70-84%	            Medium	                    Recheck image
    70%	                Low	                        Retry OCR

    but we decide lower_conf = 0.8 --> 80%

"""
LOW_CONFIDENCE = 0.8 


def main():

    recognizer = LicensePlateRecognizer(
        onnx_model_path=MODEL_FILE, plate_config_path=CONFIG_FILE, device="cpu"
    )

    # 1. The list of crops comes from labels.csv
    with open(DATA_FOLDER / "labels.csv", newline="", encoding="utf-8") as file:
        rows = list(csv.DictReader(file))

    results = []
    correct = 0
    wrong = 0
    for row in rows:
        crop_file = DATA_FOLDER / row["image_path"]
        if not crop_file.exists():
            print(f"{crop_file.name}: file not found, skipped")
            continue

        # 2. Read the crop and compare it with the typed label
        text, confidence = read_plate(recognizer, crop_file)
        result = compare(row["plate_text"], text)
        if result == "correct":
            correct = correct + 1
        if result == "WRONG":
            wrong = wrong + 1

        note = ""
        if confidence < LOW_CONFIDENCE:
            note = "<- low confidence"
        print(f"{crop_file.name:12} {text:10} {confidence:.3f}  {result:9} {note}")
        results.append([row["image_path"], row["plate_text"], text, f"{confidence:.3f}", result])

    # 3. Save the results
    with open(DATA_FOLDER / "baseline_results.csv", "w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(["image_path", "label", "read", "confidence", "result"])
        writer.writerows(results)

    # 4. The score, only for crops with a typed label
    print(f"\n{len(results)} crops read")
    if correct + wrong == 0:
        print("No labels yet: type them in data/labels.csv to get a score")
    else:
        score = 100 * correct / (correct + wrong)
        print(f"Correct: {correct} of {correct + wrong} ({score:.1f}%)")


if __name__ == "__main__":
    main()
