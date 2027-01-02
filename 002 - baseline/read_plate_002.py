# Read one crop; return the text and the conf of its weaks character

def read_plate(recognizer, crop_file):

    prediction = recognizer.run_one(str(crop_file), return_confidence=True)
    text = prediction.plate


    """"
        The model alway give 10 conf, one per slot use only the slot
        that have a character, not the empty onces

        compare fixed 10 slot of characters:
            1     A     B     3     _       _       _     _     _       _
                                                                        --> 0.99  0.79  0.98  1.00
                                                                        --> confidence plate = 0.79
    """
    character_confidences = prediction.char_probs[:len(text)]
    if len(character_confidences) == 0:
        return text, 0.0

    # One wrong character makes the whole plate wrong, so the weakest one decides
    return text, float(min(character_confidences))
