# Read one crop; return the text and the conf of its weaks character

def read_plate(recognizer, crop_file):

    prediction = recognizer.run_one(str(crop_file), return_confidence=True)
    text = prediction.plate

    # The model always gives 10 confidences, one per slot.
    # Use only the slots that have a character, not the empty ones.
    character_confidences = prediction.char_probs[:len(text)]
    if len(character_confidences) == 0:
        return text, 0.0

    # One wrong character makes the whole plate wrong, so the weakest one decides
    return text, float(min(character_confidences))
