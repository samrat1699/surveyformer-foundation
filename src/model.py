import torch
import torch.nn as nn

class ClusterAwareBlock(nn.Module):
    def __init__(self, d_model=64, n_heads=4, dropout=0.2):
        super().__init__()
        self.attn = nn.MultiheadAttention(d_model, n_heads, dropout=dropout, batch_first=True)
        self.norm1 = nn.LayerNorm(d_model)
        self.cluster_proj = nn.Sequential(nn.Linear(d_model * 2, d_model), nn.GELU(), nn.Linear(d_model, d_model))
        self.ffn = nn.Sequential(nn.Linear(d_model, d_model * 4), nn.GELU(), nn.Dropout(dropout), nn.Linear(d_model * 4, d_model))
        self.norm2 = nn.LayerNorm(d_model)
        self.drop = nn.Dropout(dropout)

    def forward(self, x, cluster_ids):
        attn_out, _ = self.attn(x, x, x)
        x = self.norm1(x + self.drop(attn_out))
        pooled = x.mean(dim=1)
        cluster_ctx = torch.zeros_like(pooled)
        for cid in torch.unique(cluster_ids):
            mask = cluster_ids == cid
            cluster_ctx[mask] = pooled[mask].mean(dim=0, keepdim=True)
        bias = self.cluster_proj(torch.cat([pooled, cluster_ctx], dim=-1)).unsqueeze(1)
        return self.norm2(x + self.drop(self.ffn(x + bias)))

class SurveyFormerV2(nn.Module):
    def __init__(self, n_num, cat_dims, d_model=64, n_heads=4, n_layers=2, dropout=0.2):
        super().__init__()
        self.num_proj = nn.Linear(n_num, d_model)
        self.cat_embs = nn.ModuleList([nn.Embedding(max(2, c), d_model) for c in cat_dims])
        self.w_proj = nn.Linear(1, d_model)
        self.blocks = nn.ModuleList([ClusterAwareBlock(d_model, n_heads, dropout) for _ in range(n_layers)])
        self.drop = nn.Dropout(dropout)
        self.head = nn.Linear(d_model, 1)

    def forward(self, x_num, x_cat, log_w, cluster_ids):
        toks = [self.num_proj(x_num).unsqueeze(1)]
        for emb, col in zip(self.cat_embs, x_cat.unbind(dim=1)):
            toks.append(emb(col).unsqueeze(1))
        toks.append(self.w_proj(log_w.unsqueeze(-1)).unsqueeze(1))
        h = torch.cat(toks, dim=1)
        for blk in self.blocks:
            h = blk(h, cluster_ids)
        return self.head(self.drop(h.mean(dim=1))).squeeze(-1)
