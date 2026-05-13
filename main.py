import os
import warnings

os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'
os.environ['TF_ENABLE_ONEDNN_OPTS'] = '0'

warnings.filterwarnings('ignore')

import numpy as np
import pandas as pd
import tensorflow as tf
from sklearn.model_selection import train_test_split

print("Loading dataset...")

train_df = pd.read_csv("sign_mnist_train.csv")
test_df = pd.read_csv("sign_mnist_test.csv")

print("Dataset loaded")
print("Train shape:", train_df.shape)
print("Test shape:", test_df.shape)
def load_data(df):
    y = df['label'].values
    x = df.drop('label', axis=1).values
    mask = y < 24
    y = y[mask]
    x = x[mask]

    x = x.reshape(-1, 28, 28, 1).astype("float32") / 255.0
    y = tf.keras.utils.to_categorical(y, 24)

    return x, y

print("Preprocessing...")

X_train, Y_train = load_data(train_df)
X_test, Y_test = load_data(test_df)

print(" Preprocessing done")
X_train, X_val, Y_train, Y_val = train_test_split(
    X_train, Y_train, test_size=0.2, random_state=42
)

print("Data split done")
print("Building model...")

model = tf.keras.models.Sequential([
    tf.keras.layers.Conv2D(32, (3,3), activation='relu', input_shape=(28,28,1)),
    tf.keras.layers.MaxPooling2D(2,2),

    tf.keras.layers.Conv2D(64, (3,3), activation='relu'),
    tf.keras.layers.MaxPooling2D(2,2),

    tf.keras.layers.Flatten(),
    tf.keras.layers.Dense(128, activation='relu'),
    tf.keras.layers.Dropout(0.3),

    tf.keras.layers.Dense(24, activation='softmax')
])

model.compile(
    optimizer='adam',
    loss='categorical_crossentropy',
    metrics=['accuracy']
)

print("⚙ Model ready")
print("Training started...")

history = model.fit(
    X_train, Y_train,
    validation_data=(X_val, Y_val),
    epochs=3,   # keep small first
    batch_size=32
)

print("Training done")

loss, acc = model.evaluate(X_test, Y_test)

print("Test Accuracy:", acc)

model.save("sign_language_model.h5")

print("Model saved")


pred = model.predict(X_test[:1])

print("Predicted class:", np.argmax(pred))