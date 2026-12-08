import torch


text = open("verilog.txt", errors = 'ignore').read()

dif_chars = sorted(set(text))

model = torch.nn.Sequential(
    torch.nn.Linear(256*len(dif_chars),256),
    torch.nn.ReLU(),
    torch.nn.Linear(256,256),
    torch.nn.ReLU(),
    torch.nn.Linear(256,len(dif_chars))
).cuda()

model.load_state_dict(torch.load("verilog_mlp.pt"))

spot = text.index("\0")
promt = input("promt\t")
text_so_far = text[spot-255 : spot+1] + promt

for i in range(500):
    last = text_so_far[-256:]
    x = torch.tensor([dif_chars.index(c) for c in last]).cuda()
    x = torch.nn.functional.one_hot(x, len(dif_chars)).float().view(1, -1)
    probs = torch.softmax(model(x)[0]/0.7 , dim=0)
    guess = torch.multinomial(probs, 1).item()
    text_so_far = text_so_far + dif_chars[guess]

print(text_so_far[256:])
