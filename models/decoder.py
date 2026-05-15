import torch
import torch.nn as nn
from .kv_cache import KVCache
from .waitk_mask import WaitKAttentionMask
from .waitk_mask import generate_wait_k_mask
from .multi_stream_embedding import MultiStreamEmbedding

class StreamingSimultaneousDecoder(nn.Module):
    def __init__(self, k: int, d_model: int, n_head: int, vocab_sizes: list):
        super().__init__()
        assert d_model % n_head == 0
        self.k = k
        self.d_model = d_model
        self.n_head = n_head
        self.head_dim = d_model // n_head
        
        self.embedding = MultiStreamEmbedding(vocab_sizes, d_model)
        self.mask_engine = WaitKAttentionMask(k=k)
        
        self.q_proj = nn.Linear(d_model, d_model)
        self.k_proj = nn.Linear(d_model, d_model)
        self.v_proj = nn.Linear(d_model, d_model)
        self.out_proj = nn.Linear(d_model, d_model)
        
        self.fc_out = nn.Linear(d_model, vocab_sizes[0])
        
    def forward_full(self, streams: list[torch.Tensor]) -> torch.Tensor:
        x = self.embedding(streams, t_offset=0) 
        B, T, D = x.shape
        
        q = self.q_proj(x).view(B, T, self.n_head, self.head_dim).transpose(1, 2)
        k_val = self.k_proj(x).view(B, T, self.n_head, self.head_dim).transpose(1, 2)
        v_val = self.v_proj(x).view(B, T, self.n_head, self.head_dim).transpose(1, 2)
        
        scores = torch.matmul(q, k_val.transpose(-2, -1)) / (self.head_dim ** 0.5)
        
        mask = self.mask_engine(target_len=T, source_len=T, device=x.device)
        scores = scores.masked_fill(mask == float('-inf'), float('-inf'))
        weights = torch.softmax(scores, dim=-1)
        
        context = torch.matmul(weights, v_val)
        context = context.transpose(1, 2).contiguous().view(B, T, D)
        
        out = self.out_proj(context)
        return self.fc_out(out)

    def forward_read(self, chunk: list[torch.Tensor], cache: KVCache, t_offset: int):
        """
        READ State: Ingest a chunk of incoming tokens and append to cache.
        """
        x = self.embedding(chunk, t_offset=t_offset) 
        B, T_chunk, D = x.shape
        
        k_val = self.k_proj(x).view(B, T_chunk, self.n_head, self.head_dim).transpose(1, 2)
        v_val = self.v_proj(x).view(B, T_chunk, self.n_head, self.head_dim).transpose(1, 2)
        
        cache.update(k_val, v_val)

    def forward_write(self, target: list[torch.Tensor], cache: KVCache, t_offset: int) -> torch.Tensor:
        """
        WRITE State: Emit exactly 1 predicted target token utilizing cached K and V.
        This does NOT add the target token to the KV cache, it just queries the existing cache.
        """
        x = self.embedding(target, t_offset=t_offset)
        B, T_chunk, D = x.shape
        assert T_chunk == 1
        
        q = self.q_proj(x).view(B, 1, self.n_head, self.head_dim).transpose(1, 2)
        
        k_active, v_active = cache.get_active() 
        scores = torch.matmul(q, k_active.transpose(-2, -1)) / (self.head_dim ** 0.5)
        
        mask = generate_wait_k_mask(target_len=t_offset + 1, source_len=cache.cache_index, k=self.k, device=x.device)
        mask_slice = mask[:, :, -1:, :] 
        
        scores = scores.masked_fill(mask_slice == float('-inf'), float('-inf'))
        weights = torch.softmax(scores, dim=-1)
        
        context = torch.matmul(weights, v_active)
        context = context.transpose(1, 2).contiguous().view(B, 1, D)
        
        out = self.out_proj(context)
        return self.fc_out(out)
