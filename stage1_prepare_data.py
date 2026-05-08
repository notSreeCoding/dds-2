import os
import shutil
import tensorflow as tf
import matplotlib.pyplot as plt
import numpy as np
from tensorflow.keras import layers
from tensorflow.keras.applications.mobilenet_v2 import preprocess_input

# --- 1. CONFIGURATION ---
SOURCE_PATH = r"D:\project-2\dataset_B_Eye_Images"
BASE_DATASET_DIR = r"D:\project-2\dataset"
IMG_SIZE = (96, 96)
BATCH_SIZE = 32
SEED = 42

# Define class mapping
CLASS_MAP = {
    "Closed": ["closedLeftEyes", "closedRightEyes"],
    "Open": ["openLeftEyes", "openRightEyes"]
}

def organize_dataset():
    """Consolidates the 4 source folders into 2 classes for training."""
    print("--- Reorganizing Dataset ---")
    for category, source_folders in CLASS_MAP.items():
        target_dir = os.path.join(BASE_DATASET_DIR, category)
        os.makedirs(target_dir, exist_ok=True)
        
        total_copied = 0
        for folder in source_folders:
            folder_path = os.path.join(SOURCE_PATH, folder)
            if not os.path.exists(folder_path):
                print(f"Warning: {folder_path} not found.")
                continue
            
            for filename in os.listdir(folder_path):
                src_file = os.path.join(folder_path, filename)
                # Prefix filename with folder name to avoid collisions
                dst_file = os.path.join(target_dir, f"{folder}_{filename}")
                if not os.path.exists(dst_file):
                    shutil.copy2(src_file, dst_file)
                    total_copied += 1
        print(f"Category '{category}': {total_copied} images copied to {target_dir}")

def load_and_preprocess():
    """Loads the dataset and applies preprocessing/augmentation."""
    print("\n--- Loading Dataset ---")
    
    # Load training set
    train_ds = tf.keras.utils.image_dataset_from_directory(
        BASE_DATASET_DIR,
        validation_split=0.2,
        subset="training",
        seed=SEED,
        image_size=IMG_SIZE,
        batch_size=BATCH_SIZE,
        shuffle=True
    )

    # Load validation set
    val_ds = tf.keras.utils.image_dataset_from_directory(
        BASE_DATASET_DIR,
        validation_split=0.2,
        subset="validation",
        seed=SEED,
        image_size=IMG_SIZE,
        batch_size=BATCH_SIZE,
        shuffle=True
    )

    class_names = train_ds.class_names
    print(f"Class Names: {class_names}")

    # Count images per class (Dynamic Check)
    open_count = len(os.listdir(os.path.join(BASE_DATASET_DIR, "Open")))
    closed_count = len(os.listdir(os.path.join(BASE_DATASET_DIR, "Closed")))
    print(f"Total Images: {open_count + closed_count}")
    print(f" - Open images: {open_count}")
    print(f" - Closed images: {closed_count}")

    # --- Preprocessing and Light Augmentation ---
    
    # MobileNetV2 Preprocessing Layer
    # preprocess_input expects pixel values in [0, 255] and converts to [-1, 1]
    
    augmentation_layers = tf.keras.Sequential([
        layers.RandomFlip("horizontal"),
        layers.RandomRotation(0.02), # ~7.2 degrees
        layers.RandomZoom(0.1),
    ])

    def prepare(ds, augment=False):
        # Apply MobileNetV2 preprocessing
        ds = ds.map(lambda x, y: (preprocess_input(x), y), num_parallel_calls=tf.data.AUTOTUNE)
        
        if augment:
            ds = ds.map(lambda x, y: (augmentation_layers(x, training=True), y), 
                        num_parallel_calls=tf.data.AUTOTUNE)
        
        return ds.prefetch(buffer_size=tf.data.AUTOTUNE)

    train_ds = prepare(train_ds, augment=True)
    val_ds = prepare(val_ds)

    # Check first batch shape
    for images, labels in train_ds.take(1):
        print(f"Batch Image Shape: {images.shape}")
        print(f"Batch Label Shape: {labels.shape}")
        break

    return train_ds, val_ds, class_names

def visualize_samples(dataset, class_names):
    """Saves a grid of samples to dataset_samples.png."""
    plt.figure(figsize=(10, 10))
    for images, labels in dataset.take(1):
        for i in range(16):
            if i >= len(images): break
            plt.subplot(4, 4, i + 1)
            # Re-scale back to [0, 1] for visualization as preprocess_input maps to [-1, 1]
            img = (images[i].numpy() + 1.0) / 2.0
            plt.imshow(img)
            plt.title(class_names[labels[i]])
            plt.axis("off")
    
    output_file = "dataset_samples.png"
    plt.savefig(output_file)
    plt.close()
    print(f"\nSample grid saved as: {output_file}")

if __name__ == "__main__":
    if not os.path.exists(BASE_DATASET_DIR):
        organize_dataset()
    else:
        print(f"Dataset directory '{BASE_DATASET_DIR}' already exists. Skipping reorganization.")
    
    train, val, classes = load_and_preprocess()
    visualize_samples(train, classes)
    print("\nSTAGE 1 COMPLETE: Dataset is ready for training.")
