import torch

class KVCache:
    def __init__(self, b: int, n_head: int, max_seq_len: int, head_dim: int, device: torch.device = None):
        """
        Pre-allocates a fixed memory buffer on the target device to prevent dynamic memory allocation overhead.
        
        Buffer Shape: (B, n_head, max_seq_len, head_dim)
        """
        self.b = b
        self.n_head = n_head
        self.max_seq_len = max_seq_len
        self.head_dim = head_dim
        self.device = device
        
        # Pre-allocate K and V buffers
        # K shape: (B, n_head, max_seq_len, head_dim)
        self.k_cache = torch.zeros((b, n_head, max_seq_len, head_dim), device=device)
        # V shape: (B, n_head, max_seq_len, head_dim)
        self.v_cache = torch.zeros((b, n_head, max_seq_len, head_dim), device=device)
        
        # Pointer-based buffer tracking
        self.cache_index = 0

    def update(self, k: torch.Tensor, v: torch.Tensor):
        """
        Slice and update active memory blocks in-place during the forward pass.
        
        Args:
            k (torch.Tensor): New key projection, shape (B, n_head, seq_len, head_dim)
            v (torch.Tensor): New value projection, shape (B, n_head, seq_len, head_dim)
        """
        seq_len = k.size(2)
        assert self.cache_index + seq_len <= self.max_seq_len, "Buffer saturation occurs!"
        
        # In-place update
        self.k_cache[:, :, self.cache_index:self.cache_index+seq_len, :] = k
        self.v_cache[:, :, self.cache_index:self.cache_index+seq_len, :] = v
        self.cache_index += seq_len
        
    def get_active(self):
        """
        Returns the active cached K and V up to cache_index.
        
        Returns:
            Tuple[torch.Tensor, torch.Tensor]: 
                K: (B, n_head, cache_index, head_dim)
                V: (B, n_head, cache_index, head_dim)
        """
        return (
            self.k_cache[:, :, :self.cache_index, :],
            self.v_cache[:, :, :self.cache_index, :]
        )
