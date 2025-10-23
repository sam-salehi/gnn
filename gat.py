# A from scratch implementation of Graph Attention Neural nets.

from re import L
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


class GATLayer(nn.Module):
    def __init__(self, in_dim, out_dim, alpha=0.2):
        super().__init__()
        self.W = nn.Linear(in_dim, out_dim, bias=False)
        self.a = nn.Parameter(torch.empty(size=(2 * out_dim, 1)))
        nn.init.xavier_uniform_(self.a.data, gain=1.414)
        self.leakyrelu = nn.leakyReLU(alpha)

    def forward(self, h, adj):
        """
        h: [N,in_dim]
        adj: [N,N]
        returns: [N,out_dim]
        """

        N = h.size(0)

        Wh = self.W(h)

        Whv = Wh.repeat(1, N).view(N * N, -1)
        Whu = Wh.repeat(N, 1)
        concat = torch.cat([Whv, Whu], dim=1)  # [N*N, output_dim * 2]

        e = self.leakyrelu(torch.matmul(concat, self.a)).view(N, N)

        zero_vec = -9e15 * torch.ones_like(e)
        e = torch.where(adj > 0, e, zero_vec)

        attention = F.softmax(e, dim=1)
        h_prime = torch.matmul(attention, Wh)

        return F.elu(h_prime)


class GatLayerMultiHead(nn.Module):
    def __init__(self, in_dim, out_dim, num_heads=4, alpha=0.2, concat=True):
        super().__init__()
        self.num_heads = num_heads
        self.concat = concat
        self.W = nn.ModuleList(
            [nn.Linear(in_dim, out_dim, bias=False) for _ in range(num_heads)]
        )
        self.a = nn.ParameterList(
            [nn.Parameter(torch.empty(size=(2 * out_dim, 1)))
             for _ in range(num_heads)]
        )
        for a_i in self.a:
            nn.init.xavier_uniform_(a_i.data, gain=1.414)
        self.leakyrelu = nn.LeakyReLU(alpha)

    def forward(self, h, adj):
        N = h.size(0)
        head_outputs = []
        for head in range(self.num_heads):
            Wh = self.W[head](h)
            Wh_v = Wh.repeat(1, N).view(N * N, -1)
            Wh_u = Wh.repeat(N, 1)
            concat = torch.cat([Wh_v, Wh_u], dim=1)
            e = self.leakyrelu(torch.matmul(concat, self.a[head])).view(N, N)
            zero_vec = -9e15 * torch.ones_like(e)
            e = torch.where(adj > 0, e, zero_vec)
            attention = F.softmax(e, dim=1)
            h_prime = torch.matmul(attention, Wh)
            head_outputs.append(h_prime)
        if self.concat:
            return F.elu(torch.cat(head_outputs, dim=1))
        else:
            return torch.mean(torch.stack(head_outputs), dim=0)
