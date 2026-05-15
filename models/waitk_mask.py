import torch
import torch.nn as nn

def generate_wait_k_mask(target_len: int, source_len: int, k: int, device: torch.device = None) -> torch.Tensor:
    """
    Generates a wait-k causal attention mask.
    
    Mathematical Formulation:
    M(t, s) = 0 if s <= min(t + k - 1, S - 1) else -inf
    
    Args:
        target_len (int): T, the target sequence length.
        source_len (int): S, the source stream length.
        k (int): The mandatory latency delay parameter.
        device (torch.device, optional): The device to create the tensor on.
        
    Returns:
        torch.Tensor: A float mask of shape (1, 1, target_len, source_len) 
                      compatible with multi-head attention broadcasting.
    """
    mask = torch.ones((target_len, source_len), device=device)
    # create standard wait-k mask with torch.tril and diagonal = k - 1
    mask = torch.tril(mask, diagonal=k - 1)
    
    # Return shape: (1, 1, target_len, source_len) to allow broadcasting over (B, n_head, T, S)
    float_mask = mask.masked_fill(mask == 0, float('-inf')).masked_fill(mask == 1, 0.0)
    return float_mask.view(1, 1, target_len, source_len)

class WaitKAttentionMask(nn.Module):
    def __init__(self, k: int):
        super().__init__()
        self.k = k

    def forward(self, target_len: int, source_len: int, device: torch.device = None) -> torch.Tensor:
        """
        Constructs the wait-k mask and ensures shape matching.
        
        Args:
            target_len (int): T
            source_len (int): S
            device: target device
            
        Returns:
            torch.Tensor: (1, 1, T, S)
        """
        mask = generate_wait_k_mask(target_len, source_len, self.k, device)
        assert mask.shape == (1, 1, target_len, source_len), f"Expected shape (1, 1, {target_len}, {source_len}), got {mask.shape}"
        return mask
