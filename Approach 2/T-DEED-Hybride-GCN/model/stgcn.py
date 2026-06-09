import torch
import torch.nn as nn
import numpy as np



class Graph:

    def __init__(self, layout='coco', strategy='spatial', max_hop=1, dilation=1):
        self.max_hop = max_hop
        self.dilation = dilation
        self.get_edge(layout)
        self.hop_dis = get_hop_distance(self.num_node, self.edge, max_hop=max_hop)
        self.get_adjacency(strategy)

    def get_edge(self, layout):
        if layout == 'openpose':
            self.num_node = 18
            self_link = [(i, i) for i in range(self.num_node)]
            neighbor_link = [
                (4,3),(3,2),(7,6),(6,5),(13,12),(12,11),(10,9),(9,8),
                (11,5),(8,2),(5,1),(2,1),(0,1),(15,0),(14,0),(17,15),(16,14),
            ]
            self.edge = self_link + neighbor_link
            self.center = 1

        elif layout == 'ntu-rgb+d':
            self.num_node = 25
            self_link = [(i, i) for i in range(self.num_node)]
            neighbor_1base = [
                (1,2),(2,21),(3,21),(4,3),(5,21),(6,5),(7,6),(8,7),(9,21),
                (10,9),(11,10),(12,11),(13,1),(14,13),(15,14),(16,15),(17,1),
                (18,17),(19,18),(20,19),(22,23),(23,8),(24,25),(25,12),
            ]
            neighbor_link = [(i-1, j-1) for (i, j) in neighbor_1base]
            self.edge = self_link + neighbor_link
            self.center = 20 

        elif layout == 'coco':
            self.num_node = 17
            self_link = [(i, i) for i in range(self.num_node)]
            neighbor_link = [
                (0, 1), (0, 2), (1, 3), (2, 4),       
                (5, 6),                                  
                (5, 7), (7, 9),                         
                (6, 8), (8, 10),                       
                (5, 11), (6, 12), (11, 12),             
                (11, 13), (13, 15),                      
                (12, 14), (14, 16),                     
            ]
            self.edge = self_link + neighbor_link
            self.center = 11  #

        else:
            raise ValueError(f'Layout inconnu : {layout}')

    def get_adjacency(self, strategy):
        valid_hop = range(0, self.max_hop + 1, self.dilation)
        adjacency = np.zeros((self.num_node, self.num_node))
        for hop in valid_hop:
            adjacency[self.hop_dis == hop] = 1
        norm_adj = normalize_digraph(adjacency)

        if strategy == 'uniform':
            A = np.zeros((1, self.num_node, self.num_node))
            A[0] = norm_adj
            self.A = A

        elif strategy == 'distance':
            A = np.zeros((len(valid_hop), self.num_node, self.num_node))
            for i, hop in enumerate(valid_hop):
                A[i][self.hop_dis == hop] = norm_adj[self.hop_dis == hop]
            self.A = A

        elif strategy == 'spatial':
            A = []
            for hop in valid_hop:
                a_root    = np.zeros((self.num_node, self.num_node))
                a_close   = np.zeros((self.num_node, self.num_node))
                a_further = np.zeros((self.num_node, self.num_node))
                for i in range(self.num_node):
                    for j in range(self.num_node):
                        if self.hop_dis[j, i] == hop:
                            d_j = self.hop_dis[j, self.center]
                            d_i = self.hop_dis[i, self.center]
                            if d_j == d_i:
                                a_root[j, i] = norm_adj[j, i]
                            elif d_j > d_i:
                                a_close[j, i] = norm_adj[j, i]
                            else:
                                a_further[j, i] = norm_adj[j, i]
                if hop == 0:
                    A.append(a_root)
                else:
                    A.append(a_root + a_close)
                    A.append(a_further)
            self.A = np.stack(A)

        else:
            raise ValueError(f'Stratégie inconnue : {strategy}')


def get_hop_distance(num_node, edge, max_hop=1):
    A = np.zeros((num_node, num_node))
    for i, j in edge:
        A[j, i] = 1
        A[i, j] = 1
    hop_dis = np.full((num_node, num_node), np.inf)
    transfer_mat = [np.linalg.matrix_power(A, d) for d in range(max_hop + 1)]
    arrive_mat = np.stack(transfer_mat) > 0
    for d in range(max_hop, -1, -1):
        hop_dis[arrive_mat[d]] = d
    return hop_dis


def normalize_digraph(A):
    Dl = np.sum(A, 0)
    Dn = np.zeros_like(A)
    for i in range(A.shape[0]):
        if Dl[i] > 0:
            Dn[i, i] = Dl[i] ** (-1)
    return np.dot(A, Dn)


def normalize_undigraph(A):
    Dl = np.sum(A, 0)
    Dn = np.zeros_like(A)
    for i in range(A.shape[0]):
        if Dl[i] > 0:
            Dn[i, i] = Dl[i] ** (-0.5)
    return np.dot(np.dot(Dn, A), Dn)



class ConvTemporalGraphical(nn.Module):

    def __init__(self, in_channels, out_channels, kernel_size,
                 t_kernel_size=1, t_stride=1, t_padding=0, t_dilation=1, bias=True):
        super().__init__()
        self.kernel_size = kernel_size
        self.conv = nn.Conv2d(
            in_channels,
            out_channels * kernel_size,
            kernel_size=(t_kernel_size, 1),
            padding=(t_padding, 0),
            stride=(t_stride, 1),
            dilation=(t_dilation, 1),
            bias=bias,
        )

    def forward(self, x, A):
        assert A.size(0) == self.kernel_size
        x = self.conv(x)
        n, kc, t, v = x.size()
        x = x.view(n, self.kernel_size, kc // self.kernel_size, t, v)
        x = torch.einsum('nkctv,kvw->nctw', (x, A))
        return x.contiguous(), A


class STGCNBlock(nn.Module):

    def __init__(self, in_channels, out_channels, kernel_size,
                 stride=1, dropout=0, residual=True):
        super().__init__()
        assert len(kernel_size) == 2
        assert kernel_size[0] % 2 == 1
        padding = ((kernel_size[0] - 1) // 2, 0)

        self.gcn = ConvTemporalGraphical(in_channels, out_channels, kernel_size[1])
        self.tcn = nn.Sequential(
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_channels, out_channels,
                      (kernel_size[0], 1), (stride, 1), padding),
            nn.BatchNorm2d(out_channels),
            nn.Dropout(dropout, inplace=True),
        )

        if not residual:
            self.residual = lambda x: 0
        elif in_channels == out_channels and stride == 1:
            self.residual = lambda x: x
        else:
            self.residual = nn.Sequential(
                nn.Conv2d(in_channels, out_channels,
                          kernel_size=1, stride=(stride, 1)),
                nn.BatchNorm2d(out_channels),
            )

        self.relu = nn.ReLU(inplace=True)

    def forward(self, x, A):
        res = self.residual(x)
        x, A = self.gcn(x, A)
        x = self.tcn(x) + res
        return self.relu(x), A


class STGCN(nn.Module):

    def __init__(self, in_channels=2, num_joints=17, out_channels=256,
                 edge_importance_weighting=True, dropout=0.5,
                 graph_layout='coco', graph_strategy='spatial'):
        super().__init__()

        graph = Graph(layout=graph_layout, strategy=graph_strategy)
        A = torch.tensor(graph.A, dtype=torch.float32, requires_grad=False)
        self.register_buffer('A', A)

        spatial_ks = A.size(0) 
        temporal_ks = 9
        ks = (temporal_ks, spatial_ks)

        self.data_bn = nn.BatchNorm1d(in_channels * num_joints)

        self.st_gcn_networks = nn.ModuleList([
            STGCNBlock(in_channels,  64,          ks, 1, residual=False),
            STGCNBlock(64,           64,          ks, 1, dropout=dropout),
            STGCNBlock(64,           64,          ks, 1, dropout=dropout),
            STGCNBlock(64,           64,          ks, 1, dropout=dropout),
            STGCNBlock(64,           128,         ks, 2, dropout=dropout),
            STGCNBlock(128,          128,         ks, 1, dropout=dropout),
            STGCNBlock(128,          128,         ks, 1, dropout=dropout),
            STGCNBlock(128,          out_channels, ks, 2, dropout=dropout),
            STGCNBlock(out_channels, out_channels, ks, 1, dropout=dropout),
            STGCNBlock(out_channels, out_channels, ks, 1, dropout=dropout),
        ])

        if edge_importance_weighting:
            self.edge_importance = nn.ParameterList([
                nn.Parameter(torch.ones(self.A.size()))
                for _ in self.st_gcn_networks
            ])
        else:
            self.edge_importance = [1] * len(self.st_gcn_networks)

        self.out_channels = out_channels
        self.in_channels = in_channels
        self.num_joints = num_joints

    def forward(self, x):
        """
        Args:
            x: (B, C, V)
        Returns:
            (B, out_channels)
        """
        B, C, V = x.shape

        x = x.reshape(B, C * V)
        x = self.data_bn(x)
        x = x.reshape(B, C, V)

        x = x.unsqueeze(2)

        for gcn, importance in zip(self.st_gcn_networks, self.edge_importance):
            x, _ = gcn(x, self.A * importance)

        x = x.mean(dim=(2, 3))

        return x
    

class InterPlayerGCN(nn.Module):

    def __init__(self, feat_dim: int):
        super().__init__()
        self.fc = nn.Linear(feat_dim, feat_dim, bias=False)
        self.bn = nn.BatchNorm1d(feat_dim)
        self.relu = nn.ReLU(inplace=True)

    def forward(self, x: torch.Tensor, A: torch.Tensor) -> torch.Tensor:
        BT, M, C = x.shape

        deg = A.sum(dim=-1, keepdim=True).clamp(min=1.0)

        A_norm = A / deg                        # (BT, M, M)

        h = torch.bmm(A_norm, x)               # (BT, M, C)
        h = self.fc(h)                          # (BT, M, C)

        h = self.bn(h.reshape(BT * M, C)).reshape(BT, M, C)

        return self.relu(h + x)
