import numpy as np
import os
import tensorflow as tf
from tensorflow.keras import layers, models
from sklearn.model_selection import train_test_split

SEQUENCE_LENGTH = 30

AWAKE_DIR = "sequences/awake"
DROWSY_DIR = "sequences/drowsy"

# ==============================
# LOAD DATA
# ==============================

X = []
y = []

for file in os.listdir(AWAKE_DIR):
    seq = np.load(os.path.join(AWAKE_DIR, file))
    X.append(seq)
    y.append(0)

for file in os.listdir(DROWSY_DIR):
    seq = np.load(os.path.join(DROWSY_DIR, file))
    X.append(seq)
    y.append(1)

X = np.array(X)
y = np.array(y)

print("Dataset shape:", X.shape)

# reshape for LSTM
X = X.reshape((X.shape[0], SEQUENCE_LENGTH, 1))

# ==============================
# TRAIN TEST SPLIT
# ==============================

X_train, X_val, y_train, y_val = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# ==============================
# BUILD LSTM MODEL
# ==============================

model = models.Sequential([
    
    layers.LSTM(64, input_shape=(SEQUENCE_LENGTH,1)),
    
    layers.Dense(32, activation='relu'),
    
    layers.Dense(1, activation='sigmoid')
])

model.compile(
    optimizer='adam',
    loss='binary_crossentropy',
    metrics=['accuracy']
)

model.summary()

# ==============================
# TRAIN
# ==============================

history = model.fit(
    X_train,
    y_train,
    epochs=20,
    validation_data=(X_val,y_val),
    batch_size=16
)

# ==============================
# SAVE MODEL
# ==============================

model.save("lstm_drowsiness_model.h5")

print("LSTM model saved!")