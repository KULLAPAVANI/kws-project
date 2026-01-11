import os
import numpy as np
import librosa
from tensorflow.keras.models import load_model

# ===============================
# PATHS
# ===============================
BASE_DIR = os.path.abspath(os.path.dirname(__file__))

MODEL_PATH = os.path.join(BASE_DIR, "kws_all_members_model.keras")
LABEL_PATH = os.path.join(BASE_DIR, "label_classes.npy")

TEST_AUDIO_PATH = os.path.join(BASE_DIR, "test_audio.mp3")  # <-- YOUR MP3

# ===============================
# PARAMETERS (SAME AS TRAINING)
# ===============================
SR = 16000
N_MFCC = 13
MAX_LEN = 100
WINDOW_DURATION = 1.0    # seconds
HOP_DURATION = 0.2       # seconds

# ===============================
# LOAD MODEL & LABELS
# ===============================
print("Loading model...")
model = load_model(MODEL_PATH)

labels = np.load(LABEL_PATH)
print("Model & labels loaded successfully ✅")

# ===============================
# LOAD AUDIO
# ===============================
audio, sr = librosa.load(TEST_AUDIO_PATH, sr=SR)
audio_length = len(audio) / SR

print(f"\nAudio duration: {audio_length:.2f} seconds")

# ===============================
# SLIDING WINDOW TESTING
# ===============================
window_samples = int(WINDOW_DURATION * SR)
hop_samples = int(HOP_DURATION * SR)

detections = []

for start_sample in range(0, len(audio) - window_samples, hop_samples):
    end_sample = start_sample + window_samples

    segment = audio[start_sample:end_sample]

    # MFCC
    mfcc = librosa.feature.mfcc(y=segment, sr=SR, n_mfcc=N_MFCC)

    # Pad / truncate
    if mfcc.shape[1] < MAX_LEN:
        mfcc = np.pad(mfcc, ((0, 0), (0, MAX_LEN - mfcc.shape[1])), mode="constant")
    else:
        mfcc = mfcc[:, :MAX_LEN]

    # Model input shape
    mfcc = mfcc[np.newaxis, ..., np.newaxis]

    # Prediction
    preds = model.predict(mfcc, verbose=0)
    class_id = np.argmax(preds)
    confidence = np.max(preds)

    # Threshold (important)
    if confidence > 0.6:
        keyword = labels[class_id]
        start_time = start_sample / SR
        end_time = end_sample / SR

        detections.append((keyword, start_time, end_time, confidence))

# ===============================
# PRINT RESULTS
# ===============================
print("\n==============================")
print("DETECTED KEYWORDS & TIMESTAMPS")
print("==============================")

if len(detections) == 0:
    print("❌ No keyword detected")
else:
    for k, s, e, c in detections:
        print(f"Keyword: {k:15s} | Start: {s:.2f}s | End: {e:.2f}s | Confidence: {c:.2f}")

print("\nTesting completed ✅")
