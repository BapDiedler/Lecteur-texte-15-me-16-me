import numpy as np

def predict_character(char_img, model, classes):
    """
    Prédit le caractère d'une image 28x28
    """
    img = char_img.reshape(1, 28, 28, 1) / 255.0
    pred = model.predict(img, verbose=0)
    index = np.argmax(pred)
    return classes[index]
