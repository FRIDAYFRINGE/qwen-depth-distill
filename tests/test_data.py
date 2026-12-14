"""Unit tests for token packing (verifying zero dropped tokens per sequence)."""

import torch

from layercut.data import drain_packed_blocks


def test_drain_packed_blocks_exact_length_and_shift():
    buf = list(range(12))
    blocks = list(drain_packed_blocks(buf, seq_len=4))

    assert len(blocks) == 2
    x0, y0 = blocks[0]
    x1, y1 = blocks[1]

    assert x0.tolist() == [0, 1, 2, 3]
    assert y0.tolist() == [1, 2, 3, 4]
    assert x1.tolist() == [5, 6, 7, 8]
    assert y1.tolist() == [6, 7, 8, 9]
    assert buf == [10, 11]
    assert x0.dtype == torch.long and y0.dtype == torch.long
