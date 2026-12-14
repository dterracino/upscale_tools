from torch.nn import Module

class RRDBNet(Module):
    def __init__(
        self, num_in_ch: int, num_out_ch: int, scale: int = 4,
        num_feat: int = 64, num_block: int = 23, num_grow_ch: int = 32,
    ) -> None: ...
