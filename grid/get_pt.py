import torch

data_path = "expert.pt"
data = torch.load(data_path)

for i in range(len(data)):
    if data[i][4]:
        print(data[i])
        exit()
        # if data[i][2] < 1e-3:
        #     print(data[i])
        # data[i][2] = torch.clamp(data[i][2], min=1e-3, max=1e8)

# torch.save(data, data_path)