# Remove what the OCR model-Ai can't write: '-', '.' and space: ' '

def clean_text(text):
    text = text.upper()
    text = text.replace("-", "")
    text = text.replace(".", "")
    text = text.replace(" ", "")
    return text
