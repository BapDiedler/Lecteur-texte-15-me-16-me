import cv2
from preprocess import preprocess
from segment import segment_characters
from predict import predict_character
import tensorflow as tf

# Charger le modèle et les classes
model = tf.keras.models.load_model("../models/alphabet_model.h5")
CLASSES = ["A","B","C","D","E"]  # adapter à ton alphabet

# Charger images
original = cv2.imread("../data/raw/test.jpg")
binary = preprocess("../data/raw/test.jpg")

# Segmentation
characters = segment_characters(binary)

# Dessiner les boîtes + afficher la prédiction
for (x, y, w, h, char_img) in characters:
    # Prédiction du caractère
    predicted_char = predict_character(char_img, model, CLASSES)

    # Rectangle vert
    cv2.rectangle(
        original,
        (x, y),
        (x + w, y + h),
        (0, 255, 0),
        2
    )

    # Texte au-dessus du rectangle
    cv2.putText(
        original,
        predicted_char,
        (x, y - 5),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.8,
        (0, 0, 255),
        2
    )

# Affichage final
cv2.imshow("Caractères détectés et prédits", original)
cv2.waitKey(0)
cv2.destroyAllWindows()
