import os
import cv2
import numpy as np
import tensorflow as tf
from sklearn.model_selection import train_test_split

# =========================
# PARAMÈTRES
# =========================

DATASET_PATH = "../data/dataset"
IMG_SIZE = 28
EPOCHS = 30

# =========================
# CHARGEMENT DU DATASET
# =========================

X = []
y = []
classes = sorted(os.listdir(DATASET_PATH))

print("Classes détectées :", classes)

for label, char in enumerate(classes):
    char_dir = os.path.join(DATASET_PATH, char)
    
    for img_name in os.listdir(char_dir):
        img_path = os.path.join(char_dir, img_name)
        
        img = cv2.imread(img_path, cv2.IMREAD_GRAYSCALE)
        img = cv2.resize(img, (IMG_SIZE, IMG_SIZE))
        
        X.append(img)
        y.append(label)

X = np.array(X) / 255.0
y = np.array(y)

# Ajouter la dimension "canal"
X = X.reshape(-1, IMG_SIZE, IMG_SIZE, 1)

# =========================
# SÉPARATION TRAIN / TEST
# =========================

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# =========================
# MODÈLE CNN
# =========================

model = tf.keras.models.Sequential([
    tf.keras.layers.Conv2D(32, (3,3), activation="relu", input_shape=(28,28,1)),
    tf.keras.layers.MaxPooling2D((2,2)),
    
    tf.keras.layers.Conv2D(64, (3,3), activation="relu"),
    tf.keras.layers.MaxPooling2D((2,2)),
    
    tf.keras.layers.Flatten(),
    tf.keras.layers.Dense(128, activation="relu"),
    tf.keras.layers.Dense(len(classes), activation="softmax")
])

model.compile(
    optimizer="adam",
    loss="sparse_categorical_crossentropy",
    metrics=["accuracy"]
)

# =========================
# ENTRAÎNEMENT
# =========================

model.fit(
    X_train,
    y_train,
    epochs=EPOCHS,
    validation_data=(X_test, y_test)
)

# =========================
# SAUVEGARDE
# =========================

os.makedirs("../models", exist_ok=True)
model.save("../models/alphabet_model.h5")

# Sauvegarde des classes
with open("../models/classes.txt", "w") as f:
    for c in classes:
        f.write(c + "\n")

print("Modèle entraîné et sauvegardé.")
