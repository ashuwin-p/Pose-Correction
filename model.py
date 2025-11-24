import torch
import torch.nn as nn
import torch.nn.functional as F
from graph import Graph

class ConvTemporalGraphical(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, t_kernel_size=1, t_stride=1, t_padding=0, t_dilation=1, bias=True):
        super().__init__()
        self.kernel_size = kernel_size
        self.conv = nn.Conv2d(in_channels, out_channels * kernel_size, kernel_size=(t_kernel_size, 1), padding=(t_padding, 0), stride=(t_stride, 1), dilation=(t_dilation, 1), bias=bias)

    def forward(self, x, A):
        assert A.size(0) == self.kernel_size
        x = self.conv(x)
        n, kc, t, v = x.size()
        x = x.view(n, self.kernel_size, kc // self.kernel_size, t, v)
        x = torch.einsum('nkctv,kvw->nctw', (x, A))
        return x.contiguous(), A

class ST_GCN_Block(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, stride=1, dropout=0):
        super().__init__()
        self.gcn = ConvTemporalGraphical(in_channels, out_channels, kernel_size)
        self.tcn = nn.Sequential(
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_channels, out_channels, (9, 1), (stride, 1), padding=(4, 0)),
            nn.BatchNorm2d(out_channels),
            nn.Dropout(dropout, inplace=True)
        )
        if stride != 1 or in_channels != out_channels:
            self.residual = nn.Sequential(
                nn.Conv2d(in_channels, out_channels, (1, 1), (stride, 1)),
                nn.BatchNorm2d(out_channels)
            )
        else:
            self.residual = nn.Identity()
        self.relu = nn.ReLU(inplace=True)

    def forward(self, x, A):
        res = self.residual(x)
        x, A = self.gcn(x, A)
        x = self.tcn(x) + res
        return self.relu(x), A

class STGCN_Model(nn.Module):
    def __init__(self, num_classes=2, in_channels=3, t_kernel_size=9, hop_size=2, graph_strategy='uniform'):
        super().__init__()
        
        # Load Graph
        self.graph = Graph(strategy=graph_strategy)
        # Register Adjacency Matrix as buffer (part of state_dict but not a parameter)
        A = torch.tensor(self.graph.A, dtype=torch.float32, requires_grad=False)
        self.register_buffer('A', A)

        # Spatial Kernel Size (based on graph hops + 1)
        spatial_kernel_size = A.size(0)

        # Layer 1: Input -> 64
        self.layer1 = ST_GCN_Block(in_channels, 64, spatial_kernel_size, stride=1, dropout=0.25)
        # Layer 2: 64 -> 64
        self.layer2 = ST_GCN_Block(64, 64, spatial_kernel_size, stride=2, dropout=0.25)
        # Layer 3: 64 -> 128 (Paper IX-C)
        self.layer3 = ST_GCN_Block(64, 128, spatial_kernel_size, stride=2, dropout=0.25)
        
        # Classification
        self.fc = nn.Linear(128, num_classes)

    def forward(self, x):
        # Input shape: (N, C, T, V, M)
        N, C, T, V, M = x.size()
        x = x.permute(0, 4, 3, 1, 2).contiguous()
        x = x.view(N * M, V * C, T)
        x = x.view(N, M, V, C, T).permute(0, 1, 3, 4, 2).contiguous().view(N * M, C, T, V)

        x, _ = self.layer1(x, self.A)
        x, _ = self.layer2(x, self.A)
        x, _ = self.layer3(x, self.A)

        # Global Pooling (Average over Time and Vertices)
        x = F.avg_pool2d(x, x.size()[2:])
        x = x.view(N, M, -1).mean(dim=1)
        
        # Prediction
        x = self.fc(x)
        return x