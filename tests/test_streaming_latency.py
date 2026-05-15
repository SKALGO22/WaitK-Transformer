import torch
import unittest
import time
from models.decoder import StreamingSimultaneousDecoder
from models.kv_cache import KVCache

class TestStreamingLatency(unittest.TestCase):
    def test_latency_no_leaks(self):
        torch.manual_seed(42)
        k = 2
        d_model = 16
        n_head = 2
        vocab_sizes = [100]
        
        decoder = StreamingSimultaneousDecoder(k, d_model, n_head, vocab_sizes)
        decoder.eval()
        
        B = 1
        T = 512
        stream = [torch.randint(0, 100, (B, T))]
        cache = KVCache(b=B, n_head=n_head, max_seq_len=T+10, head_dim=d_model // n_head)
        
        latencies = []
        
        with torch.no_grad():
            cache_idx = 0
            for t in range(T):
                target_cache_size = min(t + k, T) 
                
                # READ state
                if cache_idx < target_cache_size:
                    chunk = [stream[0][:, cache_idx:target_cache_size]]
                    decoder.forward_read(chunk, cache, t_offset=cache_idx)
                    cache_idx = target_cache_size
                    
                # WRITE state
                token_stream = [stream[0][:, t:t+1]]
                
                start_t = time.perf_counter()
                out_t = decoder.forward_write(token_stream, cache, t_offset=t)
                end_t = time.perf_counter()
                
                latencies.append(end_t - start_t)

        avg_latency = sum(latencies) / len(latencies)
        print(f"\\nAvg latency per token: {avg_latency*1000:.3f} ms")
        self.assertTrue(avg_latency < 0.1, f"Latency too high: {avg_latency}s")

if __name__ == '__main__':
    unittest.main()
