import os
import tensorflow as tf
import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
from sklearn.metrics import confusion_matrix
from tensorflow.keras import layers, models, optimizers, callbacks
from tensorflow.keras.applications import MobileNetV2
from tensorflow.keras.applications.mobilenet_v2 import preprocess_input

# --- 1. CONFIGURATION ---
BASE_DATASET_DIR = r"D:\project-2\dataset"
MODEL_PATH = "eye_model.h5"
IMG_SIZE = (96, 96)
BATCH_SIZE = 32
SEED = 42

def load_data():
    """Loads the preprocessed dataset from Stage 1."""
    print("--- Loading Preprocessed Dataset ---")
    train_ds = tf.keras.utils.image_dataset_from_directory(
        BASE_DATASET_DIR,
        validation_split=0.2,
        subset="training",
        seed=SEED,
        image_size=IMG_SIZE,
        batch_size=BATCH_SIZE,
        shuffle=True
    )
    val_ds = tf.keras.utils.image_dataset_from_directory(
        BASE_DATASET_DIR,
        validation_split=0.2,
        subset="validation",
        seed=SEED,
        image_size=IMG_SIZE,
        batch_size=BATCH_SIZE,
        shuffle=True
    )
    
    # Apply MobileNetV2 preprocessing & Augmentation
    # (Matches stage1_prepare_data logic but in a training-ready pipeline)
    
    augmentation_layers = tf.keras.Sequential([
        layers.RandomFlip("horizontal"),
        layers.RandomRotation(0.02),
        layers.RandomZoom(0.1),
    ])

    def prepare(ds, augment=False):
        # MobileNetV2 Preprocessing
        ds = ds.map(lambda x, y: (preprocess_input(x), y), num_parallel_calls=tf.data.AUTOTUNE)
        if augment:
            ds = ds.map(lambda x, y: (augmentation_layers(x, training=True), y), 
                        num_parallel_calls=tf.data.AUTOTUNE)
        return ds.prefetch(buffer_size=tf.data.AUTOTUNE)

    train_ds = prepare(train_ds, augment=True)
    val_ds = prepare(val_ds)
    
    return train_ds, val_ds, ["Closed", "Open"]

def build_model():
    """Constructs the MobileNetV2 based model for transfer learning."""
    print("\n--- Building MobileNetV2 Model ---")
    base_model = MobileNetV2(
        input_shape=(IMG_SIZE[0], IMG_SIZE[1], 3),
        include_top=False,
        weights='imagenet'
    )
    
    # Freeze the base model initially
    base_model.trainable = False
    
    model = models.Sequential([
        base_model,
        layers.GlobalAveragePooling2D(),
        layers.Dense(128, activation='relu'),
        layers.Dropout(0.3),
        layers.Dense(1, activation='sigmoid')
    ])
    
    return model, base_model

def plot_history(histories, output_file="training_history.png"):
    """Plots combined accuracy and loss from multiple training phases."""
    acc = []
    val_acc = []
    loss = []
    val_loss = []
    
    for h in histories:
        acc.extend(h.history['accuracy'])
        val_acc.extend(h.history['val_accuracy'])
        loss.extend(h.history['loss'])
        val_loss.extend(h.history['val_loss'])

    epochs_range = range(len(acc))

    plt.figure(figsize=(12, 5))
    
    # Plot Accuracy
    plt.subplot(1, 2, 1)
    plt.plot(epochs_range, acc, label='Training Accuracy')
    plt.plot(epochs_range, val_acc, label='Validation Accuracy')
    # Mark fine-tuning point
    if len(histories) > 1:
        plt.axvline(x=len(histories[0].history['accuracy'])-0.5, color='r', linestyle='--', label='Fine-tuning Start')
    plt.legend(loc='lower right')
    plt.title('Training and Validation Accuracy')

    # Plot Loss
    plt.subplot(1, 2, 2)
    plt.plot(epochs_range, loss, label='Training Loss')
    plt.plot(epochs_range, val_loss, label='Validation Loss')
    if len(histories) > 1:
        plt.axvline(x=len(histories[0].history['accuracy'])-0.5, color='r', linestyle='--', label='Fine-tuning Start')
    plt.legend(loc='upper right')
    plt.title('Training and Validation Loss')
    
    plt.savefig(output_file)
    plt.close()
    print(f"\nTraining curves saved as: {output_file}")

def plot_confusion_matrix(model, val_ds, class_names):
    """Calculates and saves confusion matrix."""
    y_true = []
    y_pred = []
    
    for images, labels in val_ds:
        preds = model.predict(images, verbose=0)
        y_true.extend(labels.numpy())
        y_pred.extend((preds > 0.5).astype(int).flatten())
    
    cm = confusion_matrix(y_true, y_pred)
    plt.figure(figsize=(8, 6))
    sns.heatmap(cm, annot=True, fmt='d', xticklabels=class_names, yticklabels=class_names, cmap='Blues')
    plt.xlabel('Predicted')
    plt.ylabel('Actual')
    plt.title('Confusion Matrix')
    plt.savefig("confusion_matrix.png")
    plt.close()
    print("Confusion matrix saved as: confusion_matrix.png")

if __name__ == "__main__":
    train_ds, val_ds, class_names = load_data()
    model, base_model = build_model()
    
    # --- PHASE 1: FROZEN BASE ---
    print("\n--- PHASE 1: Training Top Layers (Frozen Base) ---")
    model.compile(
        optimizer=optimizers.Adam(learning_rate=0.0003),
        loss='binary_crossentropy',
        metrics=['accuracy']
    )
    
    early_stop = callbacks.EarlyStopping(monitor='val_loss', patience=3, restore_best_weights=True)
    reduce_lr = callbacks.ReduceLROnPlateau(monitor='val_loss', factor=0.3, patience=2, min_lr=1e-6)
    checkpoint = callbacks.ModelCheckpoint(MODEL_PATH, save_best_only=True, monitor='val_loss')

    history_1 = model.fit(
        train_ds,
        validation_data=val_ds,
        epochs=15,
        callbacks=[early_stop, reduce_lr, checkpoint]
    )
    
    # --- PHASE 2: FINE-TUNING ---
    print("\n--- PHASE 2: Fine-Tuning Last 20 Layers ---")
    base_model.trainable = True
    # Freeze all layers EXCEPT the last 20
    for layer in base_model.layers[:-20]:
        layer.trainable = False
        
    model.compile(
        optimizer=optimizers.Adam(learning_rate=1e-5), # Much lower LR for fine-tuning
        loss='binary_crossentropy',
        metrics=['accuracy']
    )
    
    history_2 = model.fit(
        train_ds,
        validation_data=val_ds,
        epochs=8,
        callbacks=[early_stop, reduce_lr, checkpoint]
    )
    
    # --- FINAL EVALUATION ---
    print("\n--- Training Complete. Evaluating... ---")
    plot_history([history_1, history_2])
    plot_confusion_matrix(model, val_ds, class_names)
    
    print(f"\nSTAGE 2 COMPLETE: Model saved to {MODEL_PATH}")
