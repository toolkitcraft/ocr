# compare the typed label your own of OCR make sure the Model-Ai cct_s_v2_global.onnx is accuracy

from clean_text_001 import clean_text


def compare(label, text):
    
    label = label.strip()
    if label == "":
        return "no label"  # nobody typed the answer yet
    if "?" in label:
        return "skipped"   # not a plate, or a person cannot read it
    if clean_text(label) == clean_text(text):
        return "correct"
    return "WRONG"
