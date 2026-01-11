import numpy as np

X = np.load("../features/X.npy")
y = np.load("../features/y.npy")
times = np.load("../features/timestamps.npy")

print("Total samples:", len(X))
print("Overall shape of features:", X.shape)

print("\nPrinting full MFCC values for FIRST 15 samples:\n")

for i in range(15):   
    start_time, end_time = times[i]
    print(f"Sample {i} | Start={start_time:.3f}s | End={end_time:.3f}s | Label={y[i]}")
    print("MFCC shape:", X[i].shape)
    print(X[i])
    print("\n" + "=" * 80 + "\n")
