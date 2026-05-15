import torch
import unittest
from models.decoder import StreamingSimultaneousDecoder
from models.kv_cache import KVCache

class TestKVCacheParity(unittest.TestCase):
    def test_kv_cache_parity(self):
        torch.manual_seed(42)
        k = 2
        d_model = 16
        n_head = 2
        vocab_sizes = [100]
        
        decoder = StreamingSimultaneousDecoder(k, d_model, n_head, vocab_sizes)
        decoder.eval()
        
        B = 1
        T = 15
        stream = [torch.randint(0, 100, (B, T))]
        
        with torch.no_grad():
            out_full = decoder.forward_full(stream)
            
            cache = KVCache(b=B, n_head=n_head, max_seq_len=T+10, head_dim=d_model // n_head)
            out_cached_list = []
            
            cache_idx = 0
            for t in range(T):
                target_cache_size = min(t + k, T) 
                
                # READ state: ingest missing tokens up to target_cache_size
                if cache_idx < target_cache_size:
                    chunk = [stream[0][:, cache_idx:target_cache_size]]
                    decoder.forward_read(chunk, cache, t_offset=cache_idx)
                    cache_idx = target_cache_size
                    
                # WRITE state: predict using token t.
                token_stream = [stream[0][:, t:t+1]]
                out_t = decoder.forward_write(token_stream, cache, t_offset=t)
                out_cached_list.append(out_t)
                
            out_cached = torch.cat(out_cached_list, dim=1)
            
            diff = torch.max(torch.abs(out_cached - out_full)).item()
            self.assertTrue(diff < 1e-5, f"KV cache parity failed with difference {diff}")

if __name__ == '__main__':
    unittest.main()
