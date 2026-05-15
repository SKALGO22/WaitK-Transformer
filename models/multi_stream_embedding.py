import torch
import torch.nn as nn
import math
from typing import List

class PositionalEncoding(nn.Module):
    def __init__(self, d_model: int, max_len: int = 5000):
        super().__init__()
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model))
        pe[:, 0::2] = torch.sin(position * div_term)
        if d_model % 2 == 1:
            pe[:, 1::2] = torch.cos(position * div_term[:-1])
        else:
            pe[:, 1::2] = torch.cos(position * div_term)
        self.register_buffer('pe', pe)

    def forward(self, t_offset: int, seq_len: int) -> torch.Tensor:
        """
        Returns pos encoding of shape (seq_len, d_model) starting at t_offset.
        """
        return self.pe[t_offset:t_offset+seq_len, :]

class MultiStreamEmbedding(nn.Module):
    def __init__(self, vocab_sizes: List[int], d_model: int, max_seq_len: int = 5000):
        """
        Accepts a list of Q parallel integer token sequences and maps them through independent lookups.
        
        Args:
            vocab_sizes (List[int]): Vocab sizes for Q streams.
            d_model (int): The unified hidden dimension D.
        """
        super().__init__()
        self.embeddings = nn.ModuleList([
            nn.Embedding(v_size, d_model) for v_size in vocab_sizes
        ])
        self.d_model = d_model
        self.pos_encoder = PositionalEncoding(d_model, max_len=max_seq_len)
        
    def forward(self, streams: List[torch.Tensor], t_offset: int = 0) -> torch.Tensor:
        """
        Args:
            streams (List[torch.Tensor]): List of Q tensors, each of shape (B, T)
            t_offset (int): Current time step offset for positional encoding.
                
        Returns:
            torch.Tensor: Synchronous element-wise tensor summation across the channel dimension.
                Shape: (B, T, D)
        """
        assert len(streams) == len(self.embeddings), "Number of input streams must match Q."
        
        out = None
        for q, (stream_q, emb_q) in enumerate(zip(streams, self.embeddings)):
            h_q = emb_q(stream_q)
            if out is None:
                out = h_q
            else:
                out = out + h_q
                
        T_len = out.size(1)
        pos_enc = self.pos_encoder(t_offset, T_len).unsqueeze(0) # (1, T, D)
        
        return out + pos_enc
