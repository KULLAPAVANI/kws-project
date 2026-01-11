import matplotlib.pyplot as plt

# Model names
models = [
    "Sequential CNN\n(All Members)",
    "CNN + LSTM\n(All Members)",
    "Sequential CNN\n(Single Member)"
]

# Accuracies
accuracies = [17.0, 12.55, 25.0]

plt.figure(figsize=(8, 5))
plt.plot(models, accuracies, marker='o')
plt.xlabel("Model Type")
plt.ylabel("Accuracy (%)")
plt.title("Accuracy Comparison of Different Models")
plt.grid(True)
plt.tight_layout()
plt.show()
