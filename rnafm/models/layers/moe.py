from torch import nn

class Expert(nn.Module):
    """
    定义专家（Expert）模块。
    每个专家是一个简单的全连接层（可以扩展为更复杂的网络）。
    """
    def __init__(self, input_dim, output_dim):
        super(Expert, self).__init__()
        self.fc = nn.Linear(input_dim, output_dim)

    def forward(self, x):
        return self.fc(x) #F.relu(self.fc(x))


class TopkRouter(nn.Module):
    def __init__(self, n_embed, num_experts, top_k):
        super(TopkRouter, self).__init__()
        self.top_k = top_k
        self.linear = nn.Linear(n_embed, num_experts)  # 将输入投影到专家数量

    def forward(self, mh_output):
        logits = self.linear(mh_output)  # (batch_size, tokens, num_experts)
        top_k_logits, indices = logits.topk(self.top_k, dim=-1)  # 获取前K个专家
        zeros = torch.full_like(logits, float('-inf'))  # 创建全'-inf'矩阵
        sparse_logits = zeros.scatter(-1, indices, top_k_logits)  # 填充前K个专家的值
        router_output = F.softmax(sparse_logits, dim=-1)  # Softmax归一化
        return router_output, indices


class NoisyTopkRouter(nn.Module):
    def __init__(self, n_embed, num_experts, top_k):
        super(NoisyTopkRouter, self).__init__()
        self.top_k = top_k
        self.topkroute_linear = nn.Linear(n_embed, num_experts)
        self.noise_linear = nn.Linear(n_embed, num_experts)  # 噪声层

    def forward(self, mh_output):
        logits = self.topkroute_linear(mh_output)
        noise_logits = self.noise_linear(mh_output)
        noise = torch.randn_like(logits) * F.softplus(noise_logits)  # 添加噪声
        noisy_logits = logits + noise
        top_k_logits, indices = noisy_logits.topk(self.top_k, dim=-1)
        zeros = torch.full_like(noisy_logits, float('-inf'))
        sparse_logits = zeros.scatter(-1, indices, top_k_logits)
        router_output = F.softmax(sparse_logits, dim=-1)
        return router_output, indices

class SparseMoE(nn.Module):
    def __init__(self, n_embed, out_dim, num_experts, top_k):
        super(SparseMoE, self).__init__()
        self.router = NoisyTopkRouter(n_embed, num_experts, top_k)
        self.experts = nn.ModuleList([Expert(n_embed, out_dim) for _ in range(num_experts)])
        self.top_k = top_k
        self.out_dim = out_dim

    def forward(self, x):
        gating_output, indices = self.router(x)
        final_output = torch.zeros((x.shape[0], x.shape[1], self.out_dim)).to(x)  # 初始化输出
        flat_x = x.view(-1, x.size(-1))  # 展平输入
        flat_gating_output = gating_output.view(-1, gating_output.size(-1))  # 展平路由器输出

        for i, expert in enumerate(self.experts):
            expert_mask = (indices == i).any(dim=-1)  # 选择当前专家处理的tokens
            flat_mask = expert_mask.view(-1)
            if flat_mask.any():
                expert_input = flat_x[flat_mask]  # 获取输入
                expert_output = expert(expert_input)  # 专家处理
                gating_scores = flat_gating_output[flat_mask, i].unsqueeze(1)  # 获取权重
                weighted_output = expert_output * gating_scores  # 加权输出
                final_output[expert_mask] += weighted_output #.squeeze(1)  # 累加结果

        return final_output