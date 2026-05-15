import torch
import unittest
from models.waitk_mask import generate_wait_k_mask

class TestMaskBoundaries(unittest.TestCase):
    def test_mask_boundaries(self):
        # T=10, S=10, k=2
        mask = generate_wait_k_mask(target_len=10, source_len=10, k=2)
        # mask shape: (1, 1, 10, 10)
        mask = mask.squeeze()
        
        # target token t=0 to attend strictly to source tokens s \in {0, 1}
        self.assertEqual(mask[0, 0].item(), 0.0)
        self.assertEqual(mask[0, 1].item(), 0.0)
        self.assertEqual(mask[0, 2].item(), float('-inf'))
        
        # target token t=1 to attend to s \in {0, 1, 2}
        self.assertEqual(mask[1, 0].item(), 0.0)
        self.assertEqual(mask[1, 1].item(), 0.0)
        self.assertEqual(mask[1, 2].item(), 0.0)
        self.assertEqual(mask[1, 3].item(), float('-inf'))

if __name__ == '__main__':
    unittest.main()
