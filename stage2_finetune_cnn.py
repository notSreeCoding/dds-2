import tensorflow as tf
from tensorflow.keras import layers, models, optimizers, callbacks
from tensorflow.keras.applications import MobileNetV2
from tensorflow.keras.applications.mobilenet_v2 import preprocess_input
import os

# ==============================
# CONFIG
# ==============================
DATASET_DIR = r"D:\project-2\dataset"
MODEL_PATH  = "eye_model.h5"
NEW_MODEL   = "eye_model_finetuned.h5"

IMG_SIZE = (96, 96)
BATCH_SIZE = 32
SEED = 42

# ==============================
# Load Dataset
# ==============================
train_ds = tf.keras.utils.image_dataset_from_directory(
    DATASET_DIR,
    validation_split=0.2,
    subset="training",
    seed=SEED,
    image_size=IMG_SIZE,
    batch_size=BATCH_SIZE
)

val_ds = tf.keras.utils.image_dataset_from_directory(
    DATASET_DIR,
    validation_split=0.2,
    subset="validation",
    seed=SEED,
    image_size=IMG_SIZE,
    batch_size=BATCH_SIZE
)

# Preprocessing
def prep(ds, augment=False):
    aug = tf.keras.Sequential([
        layers.RandomFlip("horizontal"),
        layers.RandomRotation(0.02),
        layers.RandomZoom(0.1),
    ])
    
    ds = ds.map(lambda x, y: (preprocess_input(x), y),
                num_parallel_calls=tf.data.AUTOTUNE)
    
    if augment:
        ds = ds.map(lambda x, y: (aug(x, training=True), y),
                    num_parallel_calls=tf.data.AUTOTUNE)

    return ds.prefetch(tf.data.AUTOTUNE)

train_ds = prep(train_ds, augment=True)
val_ds   = prep(val_ds)

# ==============================
# Load Existing Model
# ==============================
print("Loading existing model...")
model = tf.keras.models.load_model(MODEL_PATH)

# Unfreeze last 30 layers of MobileNetV2
base_model = model.layers[0]
base_model.trainable = True

for layer in base_model.layers[:-30]:
    layer.trainable = False

print("Fine-tuning last 30 layers...")

# ==============================
# Compile
# ==============================
model.compile(
    optimizer=optimizers.Adam(learning_rate=1e-5),
    loss="binary_crossentropy",
    metrics=["accuracy"]
)

# Callbacks
early_stop = callbacks.EarlyStopping(
    monitor="val_loss",
    patience=2,
    restore_best_weights=True
)

checkpoint = callbacks.ModelCheckpoint(
    NEW_MODEL,
    monitor="val_loss",
    save_best_only=True
)

# ==============================
# Train (Short)
# ==============================
model.fit(
    train_ds,
    validation_data=val_ds,
    epochs=5,
    callbacks=[early_stop, checkpoint]
)

print("\nFine-tuning complete.")
print(f"New model saved as: {NEW_MODEL}")
