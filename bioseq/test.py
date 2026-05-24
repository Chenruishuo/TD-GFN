import pickle
import os
import numpy as np
import matplotlib.pyplot as plt

data = pickle.load(open("offline_dataset/offline_data.pkl", "rb"))
# with open("offline_dataset/offline_data_final.txt", "w") as f:
#     for item in data:
#         f.write("%s\n" % item)

samples, labels = data
print(len(samples))
print(len(labels))

# Count the frequency of each label using bins
bins = np.linspace(np.min(labels), np.max(labels), 100)
counts, bin_edges = np.histogram(labels, bins=bins)
counts = (counts+1)/np.sum(counts+1)

# Compute the log of bin centers and their frequencies
bin_centers = (bin_edges[:-1] + bin_edges[1:]) / 2
log_labels = np.log(bin_centers)
log_counts = np.log(counts)  # Add 1 to avoid log(0)

# Plot the log-log relationship
plt.scatter(log_labels, log_counts)
plt.xlabel("Log of Labels")
plt.ylabel("Log of Frequency")
plt.title("Log-Log Relationship of Labels and Frequency")
plt.savefig("offline_dataset/log_log.png")

# sample_idx = [i for i in range(len(samples)) if np.log(labels[i])<=-0.15 and np.log(labels[i])>=-0.3]
# new_samples = [samples[i] for i in sample_idx]
# new_labels = [labels[i] for i in sample_idx]
# pickle.dump((new_samples, new_labels), open("offline_dataset/offline_data.pkl", "wb"))

# top100 = sorted(range(len(labels)), key=lambda i: labels[i])[-100:]
# top100_samples = [samples[i] for i in top100]
# print(top100_samples)