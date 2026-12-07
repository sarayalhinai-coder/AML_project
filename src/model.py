"""CNN used by the baseline. The GA changes these arguments (channels, kernel, dropout, fc)."""
import torch.nn as nn


class SimpleCNN(nn.Module):
    def __init__(self, n_classes, channels=(32, 64, 128, 256), kernel=3, dropout=0.3, fc=128):
        super().__init__()
        layers, c_in = [], 3
        for c in channels:
            layers += [nn.Conv2d(c_in, c, kernel, padding=kernel // 2), nn.BatchNorm2d(c), nn.ReLU(), nn.MaxPool2d(2)]
            c_in = c
        self.net = nn.Sequential(*layers, nn.AdaptiveAvgPool2d(1), nn.Flatten(),
                                 nn.Linear(c_in, fc), nn.ReLU(), nn.Dropout(dropout), nn.Linear(fc, n_classes))

    def forward(self, x):
        return self.net(x)
