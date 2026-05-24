import torch
data1 = torch.load("expert_8^2.pt")
data2 = torch.load("random_8^2.pt")
data1 = data1[-200:]
data2 = data2[-200:]
data = data1 + data2
torch.save(data, "mixed_8^2_400.pt")