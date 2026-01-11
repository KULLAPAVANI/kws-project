import numpy as np


X = np.load("../features/X.npy")
y = np.load("../features/y.npy")
times = np.load("../features/timestamps.npy")

print("Total samples:", len(X))
print("\nPrinting FIRST 100 samples (0 to 99)\n")

for i in range(100):
    start_time, end_time = times[i]
    label = y[i]

    print(f"Sample {i} | Start: {start_time:.3f}s | End: {end_time:.3f}s | Label: {label}")
