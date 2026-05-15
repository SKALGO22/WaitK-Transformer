import torch
import torch.nn as nn
from typing import List

class MultiStreamEmbedding(nn.Module):
    def __init__(self, vocab_sizes: List[int], d_model: int):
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
        
    def forward(self, streams: List[torch.Tensor]) -> torch.Tensor:
        """
        Args:
            streams (List[torch.Tensor]): List of Q tensors, each of shape (B, T)
                where B is batch size and T is sequence length.
                
        Returns:
            torch.Tensor: Synchronous element-wise tensor summation across the channel dimension.
                Shape: (B, T, D)
        """
        # H_input shape tracking:
        assert len(streams) == len(self.embeddings), "Number of input streams must match Q."
        
        out = None
        for q, (stream_q, emb_q) in enumerate(zip(streams, self.embeddings)):
            # stream_q: (B, T)
            # h_q: (B, T, D)
            h_q = emb_q(stream_q)
            if out is None:
                out = h_q
            else:
                out = out + h_q
                
        # output out: (B, T, D)
        # Note: PositionalEncoding should be added to `out` by the calling decoder.
        return out
