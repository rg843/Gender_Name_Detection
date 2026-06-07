import os
import json
import numpy as np
import tensorflow as tf
from tensorflow.keras import layers, models, applications

# Configuration
DATA_DIR = "data/registered_faces"
MODEL_PATH = "models/face_model.keras"
LABEL_MAP_PATH = "label_map.json"
IMG_SIZE = (224, 224)
BATCH_SIZE = 4  # Reduced batch size for very small datasets
EPOCHS = 50     # Increased epochs to allow more learning time for small data

def train():
    if not os.path.exists("models"):
        os.makedirs("models")

    print("Loading dataset...")
    # Load ALL data for training (no split because dataset is too small)
    train_ds = tf.keras.utils.image_dataset_from_directory(
        DATA_DIR,
        image_size=IMG_SIZE,
        batch_size=BATCH_SIZE,
        label_mode='categorical',
        shuffle=True,
        seed=123
    )

    class_names = train_ds.class_names
    print(f"Classes found: {class_names}")

    # Save label map
    label_map = {i: name for i, name in enumerate(class_names)}
    with open(LABEL_MAP_PATH, 'w') as f:
        json.dump(label_map, f)

    # Data Augmentation: Very important for small datasets
    data_augmentation = tf.keras.Sequential([
        layers.RandomFlip("horizontal"),
        layers.RandomRotation(0.2),
        layers.RandomZoom(0.2),
        layers.RandomBrightness(0.1),
    ])

    # Base Model: MobileNetV2
    base_model = applications.MobileNetV2(
        input_shape=IMG_SIZE + (3,),
        include_top=False,
        weights='imagenet'
    )
    
    # KEEP BASE MODEL FROZEN to prevent overfitting on small data
    base_model.trainable = False

    # Build the full model
    model = models.Sequential([
        layers.Input(shape=IMG_SIZE + (3,)),
        data_augmentation,
        layers.Rescaling(1./127.5, offset=-1),
        base_model,
        layers.GlobalAveragePooling2D(),
        layers.Dense(64, activation='relu'),
        layers.Dropout(0.5), 
        layers.Dense(len(class_names), activation='softmax')
    ])

    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=0.001),
        loss='categorical_crossentropy',
        metrics=['accuracy']
    )

    model.summary()

    print("Starting training on full dataset...")
    history = model.fit(
        train_ds,
        epochs=EPOCHS
    )

    print(f"Saving model to {MODEL_PATH}...")
    model.save(MODEL_PATH)
    print("Training complete!")

if __name__ == "__main__":
    train()
