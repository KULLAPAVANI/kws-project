import os
import numpy as np
import librosa

# =========================
# PATHS
# =========================
BASE_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "dataset"))
FEATURE_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "features"))
os.makedirs(FEATURE_DIR, exist_ok=True)

# =========================
# PARAMETERS
# =========================
SR = 16000
N_MFCC = 13
MAX_LEN = 100
MIN_AUDIO_LEN = int(0.05 * SR)   # 50 ms (very important)

# =========================
# STORAGE
# =========================
X = []
y = []
timestamps = []
members_list = []   # ✅ member info

# =========================
# DATA LOADING
# =========================
members = sorted(os.listdir(BASE_DIR))
print("Members found:", members)

for member in members:
    member_path = os.path.join(BASE_DIR, member)
    audio_dir = os.path.join(member_path, "audios")
    ann_dir = os.path.join(member_path, "annotations")

    if not os.path.exists(audio_dir) or not os.path.exists(ann_dir):
        print(f"❌ Skipping {member}, folders missing")
        continue

    ann_files = [f for f in os.listdir(ann_dir) if f.endswith("_Annotated.txt")]

    print(f"\nProcessing {member} | Annotation files:", len(ann_files))

    for ann_file in ann_files:
        base_name = ann_file.replace("_Annotated.txt", "")
        ann_path = os.path.join(ann_dir, ann_file)

        # ✅ support mp3 & wav
        audio_path_mp3 = os.path.join(audio_dir, base_name + ".mp3")
        audio_path_wav = os.path.join(audio_dir, base_name + ".wav")

        if os.path.exists(audio_path_mp3):
            audio_path = audio_path_mp3
        elif os.path.exists(audio_path_wav):
            audio_path = audio_path_wav
        else:
            continue

        # Load audio
        audio, _ = librosa.load(audio_path, sr=SR)

        # Read annotations
        with open(ann_path, "r") as f:
            lines = f.readlines()

        for line in lines:
            line = line.strip()

            # 🔴 Ignore comments & empty lines
            if not line or line.startswith("#"):
                continue

            parts = line.split()
            if len(parts) != 3:
                continue

            start, end, label = parts
            start, end = float(start), float(end)

            segment = audio[int(start * SR): int(end * SR)]

            # 🔴 Ignore very short segments
            if len(segment) < MIN_AUDIO_LEN:
                continue

            # MFCC
            mfcc = librosa.feature.mfcc(
                y=segment,
                sr=SR,
                n_mfcc=N_MFCC
            )

            # Padding / Truncation
            if mfcc.shape[1] < MAX_LEN:
                pad_width = MAX_LEN - mfcc.shape[1]
                mfcc = np.pad(mfcc, ((0, 0), (0, pad_width)), mode="constant")
            else:
                mfcc = mfcc[:, :MAX_LEN]

            # =========================
            # STORE
            # =========================
            X.append(mfcc)
            y.append(label)
            timestamps.append((start, end))
            members_list.append(member)

# =========================
# SAVE
# =========================
X = np.array(X)
y = np.array(y)
timestamps = np.array(timestamps)
members_list = np.array(members_list)

print("\nFINAL RESULT")
print("Total samples:", len(X))
print("X shape:", X.shape)
print("y shape:", y.shape)
print("timestamps shape:", timestamps.shape)
print("members shape:", members_list.shape)

print("\nSamples per member:")
for m in np.unique(members_list):
    print(m, ":", np.sum(members_list == m))

np.save(os.path.join(FEATURE_DIR, "X.npy"), X)
np.save(os.path.join(FEATURE_DIR, "y.npy"), y)
np.save(os.path.join(FEATURE_DIR, "timestamps.npy"), timestamps)
np.save(os.path.join(FEATURE_DIR, "members.npy"), members_list)

print("\n✅ Saved:")
print("X.npy, y.npy, timestamps.npy, members.npy")
