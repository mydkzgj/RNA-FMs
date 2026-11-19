# encoding: utf-8
"""
COVID-related hybrid models (forward_module, COVID_Model1, COVID_Hybrid_Model).
"""

import torch
import torch.nn as nn


class forward_module(nn.Module):
    def __init__(self, input_dim, output_dim, kernel_size=3, drop_rate=0.1):
        super().__init__()
        self.conv1 = nn.Conv1d(input_dim, output_dim, kernel_size, padding="same")
        self.layernorm1 = nn.LayerNorm(output_dim)
        self.drop1 = nn.Dropout(drop_rate)
        self.act1 = nn.LeakyReLU()
        self.conv2 = nn.Conv1d(output_dim, output_dim, kernel_size, padding="same")
        self.layernorm2 = nn.LayerNorm(output_dim)
        self.act2 = nn.LeakyReLU()
        self.drop2 = nn.Dropout(drop_rate)

    def forward(self, x):
        out1 = self.conv1(x)
        out1 = self.layernorm1(out1.permute(0, 2, 1)).permute(0, 2, 1)
        out1 = self.drop1(out1)
        out1 = self.act1(out1)
        out2 = self.conv2(out1)
        out2 = self.layernorm2(out2.permute(0, 2, 1)).permute(0, 2, 1)
        out2 = self.act2(out2)
        out2 = self.drop1(out2)
        return out1 + out2


class adj_attn_module(nn.Module):
    def __init__(self, input_dim, output_dim, drop_rate=0.1, n=2):
        super().__init__()
        self.n = n
        self.forward_modules = nn.ModuleList([
            forward_module(input_dim if i == 0 else output_dim, output_dim, kernel_size=3, drop_rate=drop_rate)
            for i in range(n)
        ])
        self.final_forward_module = forward_module(n * output_dim, output_dim, kernel_size=3, drop_rate=drop_rate)

    def forward(self, x, adj):
        x_a = x
        x_as = []
        for i in range(self.n):
            x_a = self.forward_modules[i](x_a)
            x_a = torch.einsum("bij,bdi->bdj", adj, x_a)
            x_as.append(x_a)
        x_a = x_as[0] if self.n == 1 else torch.cat(x_as, dim=1)
        return self.final_forward_module(x_a)


class COVID_Model1(nn.Module):
    def __init__(self, embed_in_dim, num_classes=0, num_pw_dim=0, drop_rate=0.0, out_type="seqwise"):
        super().__init__()
        self.pos_linear = nn.Linear(embed_in_dim, num_classes)
        self.pos_act = nn.ReLU()
        self.neg_linear = nn.Linear(embed_in_dim, num_classes)
        self.neg_act = nn.ELU(alpha=0.5)

    def forward(self, x):
        return self.pos_act(self.pos_linear(x)) + self.neg_act(-torch.relu(self.neg_linear(x)))


class COVID_Hybrid_Model(nn.Module):
    def __init__(self, embed_in_dim, num_classes=0, num_pw_dim=0, drop_rate=0.0, out_type="seqwise"):
        super().__init__()
        self.init_forward_module_1 = forward_module(embed_in_dim, 128, kernel_size=3)
        self.init_forward_module_2 = forward_module(128, 64, kernel_size=6)
        self.init_forward_module_3 = forward_module(64, 32, kernel_size=3)
        self.init_forward_module_4 = forward_module(32, 16, kernel_size=3)
        self.adj_attns = nn.ModuleList([adj_attn_module(240, 64) for _ in range(num_pw_dim)])
        self.adj_attns2 = nn.ModuleList([adj_attn_module(64, 32) for _ in range(num_pw_dim)])
        self.forward_module1_1 = forward_module(128 + 64 + 32 + 16, 64, kernel_size=30)
        self.forward_module1_2 = forward_module((1 + num_pw_dim) * 64, 64, kernel_size=3)
        self.forward_module2_1 = forward_module(64, 32, kernel_size=30)
        self.forward_module2_2 = forward_module((1 + num_pw_dim) * 32, 32, kernel_size=3)
        self.final_forward_module = forward_module(embed_in_dim + 64 + 32, 128, drop_rate=0.4)
        self.fc = nn.Linear(128, num_classes)

    def forward(self, x, adj_all=None):
        xs = [x]
        x1 = self.init_forward_module_1(x)
        x2 = self.init_forward_module_2(x1)
        x3 = self.init_forward_module_3(x2)
        x4 = self.init_forward_module_4(x3)
        out = torch.cat([x1, x2, x3, x4], dim=1)
        if adj_all is not None:
            x_as = [self.adj_attns[i](out, adj_all[:, i]) for i in range(adj_all.shape[1])]
            x_as.append(self.forward_module1_1(out))
            out = self.forward_module1_2(torch.cat(x_as, dim=1))
            xs.append(out)
            x_as = [self.adj_attns2[i](out, adj_all[:, i]) for i in range(adj_all.shape[1])]
            x_as.append(self.forward_module2_1(out))
            out = self.forward_module2_2(torch.cat(x_as, dim=1))
            xs.append(out)
        out = self.final_forward_module(torch.cat(xs, dim=1))
        return self.fc(out.permute(0, 2, 1)).permute(0, 2, 1)
