import torch
import random
print(torch.__version__)
print(torch.cuda.is_available())
print(torch.cuda.get_device_name(0))


text = open("verilog.txt", errors = 'ignore').read()

dif_chars = sorted(set(text))

data = torch.tensor([dif_chars.index(c)for c in text]).cuda()
split = int(0.9 * len(data))
train = data[:split]
test = data[split:]

model = torch.nn.Sequential(
    torch.nn.Linear(256*len(dif_chars),256),
    torch.nn.ReLU(),
    torch.nn.Linear(256,256),
    torch.nn.ReLU(),
    torch.nn.Linear(256,len(dif_chars))
).cuda()

optimizer = torch.optim.Adam(model.parameters(),lr = 0.001)
loss_fn = torch.nn.CrossEntropyLoss()

for epoch in range(30000):
    starts = torch.randint(0, len(train) - 257, (512,))

    x = torch.stack([train[s : s+256] for s in starts])
    x = torch.nn.functional.one_hot(x, len(dif_chars)).float().view(512, -1)
    y = train[starts + 256]

    optimizer.zero_grad()
    loss = loss_fn(model(x), y)
    loss.backward()
    optimizer.step()

    if epoch % 500 == 0:
        with torch.no_grad():
            starts = torch.randint(0, len(test) - 257, (512,))
            test_x = torch.stack([test[s:s+256]for s in starts])
            test_x = torch.nn.functional.one_hot(test_x,len(dif_chars)).float().view(512,-1)
            test_y = test[starts+256]
            print(epoch, "\tloss\t",loss_fn(model(test_x),test_y).item())
    if epoch == 15000:
        for group in optimizer.param_groups:
            group["lr"] = 0.0001

torch.save(model.state_dict(), "verilog_mlp.pt")
