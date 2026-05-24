import numpy as np
import matplotlib.pyplot as plt

datatypes = ["expert", "mixed", "random"]
seeds = [0, 1, 2]
data_lens = [400, 2000, 20000]
epochs = {"expert": 5000, "mixed": 3000, "random": 5000}
path = lambda datatype, data_len, seed: f"models/gail_{datatype}.pt_8^4_data-{data_len}_epoch-{epochs[datatype]}/seed-{seed}.txt"
rewards = {}
for datatype in datatypes:
    for data_len in data_lens:
        for seed in seeds:
            with open(path(datatype, data_len, seed), "r") as f:
                lines = f.readlines()
                real_reward = float(lines[0].split(":")[1].split("+/-")[0].strip())
                real_std = float(lines[0].split("+/-")[1].strip())
                gen_reward = float(lines[1].split(":")[1].split("+/-")[0].strip())
                gen_std = float(lines[1].split("+/-")[1].strip())
                random_reward = float(lines[2].split(":")[1].split("+/-")[0].strip())
                random_std = float(lines[2].split("+/-")[1].strip())
                rewards[(datatype, data_len, seed)] = np.array([real_reward, real_std, gen_reward, gen_std, random_reward, random_std])

uncertainty = lambda x : np.exp(-((x[0]-x[4])/x[1])**2/2) * 1 / (np.sqrt(2*np.pi) * x[1])

# Plot uncertainty in 3 subplots
# plot expert=1, mixed=0.5, random=0 in x-axis and plot the std
fig, axs = plt.subplots(1, 3, figsize=(15, 5))
for i, data_len in enumerate(data_lens):
    expert_vals = np.array([rewards[("expert", data_len, seed)] for seed in seeds])
    mixed_vals = np.array([rewards[("mixed", data_len, seed)] for seed in seeds])
    random_vals = np.array([rewards[("random", data_len, seed)] for seed in seeds])
    
    expert_uncertainties = np.array([uncertainty(expert) for expert in expert_vals])
    mixed_uncertainties = np.array([uncertainty(mixed) for mixed in mixed_vals])
    random_uncertainties = np.array([uncertainty(random) for random in random_vals])
    
    means = [np.mean(expert_uncertainties), np.mean(mixed_uncertainties), np.mean(random_uncertainties)]
    stds = [np.std(expert_uncertainties), np.std(mixed_uncertainties), np.std(random_uncertainties)]
    
    axs[i].errorbar([1, 0.5, 0], means, yerr=stds, fmt="-o", capsize=5)
    axs[i].set_title(f"Data length: {data_len}")
    axs[i].set_xlabel("Expert ratio")
    axs[i].set_ylabel("Uncertainty")
plt.savefig("uncertainty.png")





