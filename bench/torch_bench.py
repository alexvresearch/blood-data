"""Times PyTorch on the cases of `bench tensors`. Usage: torch_bench.py [threads]"""
import sys
import time
import torch
import torch.nn as nn
import torch.nn.functional as F

if len(sys.argv) > 1:
    torch.set_num_threads(int(sys.argv[1]))


def v(*s):
    n = 1
    for d in s: n *= d
    return (((torch.arange(n) * 7919) % 10007).float() / 5003.5 - 1).reshape(s)


grid, row, cube, flat = v(1000, 1000), v(1000), v(100, 100, 100), v(1000000)
square, image, kernel, large = v(512, 512), v(16, 32, 32, 32), v(32, 32, 3, 3), v(32, 32, 64, 64)
mlp = nn.Sequential(nn.Linear(784, 256), nn.ReLU(), nn.Linear(256, 10))
cnn = nn.Sequential(nn.Conv2d(1, 16, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2), nn.Conv2d(16, 32, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2), nn.Flatten(), nn.Linear(32 * 49, 10))
lstm = nn.LSTM(32, 64)
enc = nn.TransformerEncoderLayer(128, 8, 512, 0.0, batch_first=True)
opts = {m: torch.optim.Adam(m.parameters(), 1e-4) for m in (mlp, cnn)}


def train(m, x, y):
    opts[m].zero_grad()
    l = F.cross_entropy(m(x), y)
    l.backward()
    opts[m].step()
    return l


def slope(m, x):
    m.zero_grad()
    y = m(x)
    l = ((y[0] if isinstance(y, tuple) else y) ** 2).mean()
    l.backward()
    return l


CASES = {
    "add, 1000x1000 + 1000": lambda: (grid + row)[0, 5],
    "exp, 1M": lambda: grid.exp()[0, 5],
    "gelu, 1M": lambda: F.gelu(grid)[0, 5],
    "softmax, 1000x1000": lambda: grid.softmax(1)[0, 5],
    "sum over rows, 1000x1000": lambda: grid.sum(1)[5],
    "permute, 100x100x100": lambda: cube.permute(2, 0, 1).contiguous()[0, 0, 5],
    "sort, 1M": lambda: flat.sort()[0][500000],
    "matmul, 512x512": lambda: (square @ square)[0, 5],
    "conv2d 3x3, 16x32x32x32": lambda: F.conv2d(image, kernel, padding=1)[0, 0, 0, 5],
    "max_pool2d, 32x32x64x64": lambda: F.max_pool2d(large, 2)[0, 0, 0, 5],
    "layer_norm, 1000x1000": lambda: F.layer_norm(grid, (1000,))[0, 5],
    "cross_entropy, 10000x100": lambda: F.cross_entropy(grid.reshape(10000, 100), torch.arange(10000) % 100),
    "MLP step, 784-256-10, batch 128, Adam": lambda: train(mlp, v(128, 784), torch.arange(128) % 10),
    "CNN step, 2 conv layers, batch 32": lambda: train(cnn, v(32, 1, 28, 28), torch.arange(32) % 10),
    "LSTM step, 32 steps, hidden 64": lambda: slope(lstm, v(32, 32, 32)),
    "Transformer layer step, 16x64x128": lambda: slope(enc, v(16, 64, 128)),
}
for name, go in CASES.items():
    times = []
    for _ in range(15):
        a = time.perf_counter()
        r = go()
        times.append(time.perf_counter() - a)
    print(f"{name}\t{sorted(times)[7] * 1000:.3f}\t{r.item():.6g}")
