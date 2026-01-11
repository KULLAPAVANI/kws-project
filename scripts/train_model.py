import os
import numpy as np
from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import train_test_split
from tensorflow.keras.utils import to_categorical
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Conv2D, MaxPooling2D, Flatten, Dense, Dropout
from tensorflow.keras.optimizers import Adam

FEATURE_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "features"))

X = np.load(os.path.join(FEATURE_DIR, "X.npy"))        # (samples, 13, 100)
y = np.load(os.path.join(FEATURE_DIR, "y.npy"))        # labels
members = np.load(os.path.join(FEATURE_DIR, "members.npy"))

print("Total samples:", len(X))
print("Total members:", np.unique(members))
print("Total classes (keywords):", len(np.unique(y)))
encoder = LabelEncoder()
y_encoded = encoder.fit_transform(y)
y_encoded = to_categorical(y_encoded)

X = X[..., np.newaxis]   # (samples, 13, 100, 1)

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y_encoded,
    test_size=0.2,
    random_state=42
)

print("Train samples:", len(X_train))
print("Test samples:", len(X_test))

model = Sequential([
    Conv2D(32, (3,3), activation='relu', input_shape=(13,100,1)),
    MaxPooling2D((2,2)),

    Conv2D(64, (3,3), activation='relu'),
    MaxPooling2D((2,2)),

    Flatten(),
    Dense(256, activation='relu'),
    Dropout(0.4),

    Dense(y_encoded.shape[1], activation='softmax')
])

model.compile(
    optimizer=Adam(learning_rate=0.001),
    loss="categorical_crossentropy",
    metrics=["accuracy"]
)

model.summary()

history = model.fit(
    X_train,
    y_train,
    epochs=30,
    batch_size=32,
    validation_data=(X_test, y_test)
)

loss, acc = model.evaluate(X_test, y_test, verbose=0)

print("\n===================================")
print(f"FINAL OVERALL ACCURACY: {acc*100:.2f}%")
print("===================================")
model.save("kws_all_members_model.keras")
np.save("label_classes.npy", encoder.classes_)

print("Model & labels saved successfully ")