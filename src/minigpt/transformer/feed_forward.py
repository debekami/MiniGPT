from minigpt.autograd.tensor import Tensor
from minigpt.autograd.tensor_layers import Linear

FEED_FORWARDS = ("gelu", "swiglu")


def swiglu_hidden_dim(embedding_dim: int, expansion_factor: int = 4) -> int:
    """Hidden width of SwiGLU with about as many weights as a GELU MLP.

    SwiGLU has three matrices instead of two, so the hidden width is 2/3 of
    the GELU one, rounded up to a multiple of 64 (fast on tensor cores).
    """
    width = 2 * expansion_factor * embedding_dim / 3
    return int(-(-width // 64) * 64)


class FeedForward:
    def __init__(
        self,
        embedding_dim: int,
        expansion_factor: int = 4,
        activation: str = "gelu",
    ):
        """activation "gelu": fc2(gelu(fc1(x))).

        activation "swiglu": fc2(silu(x W_gate) * (x W_up)). The gate decides,
        per hidden unit, how much of the second projection passes; it usually
        trains a bit better than GELU at the same number of weights (LLaMA,
        Mistral). W_gate and W_up are one Linear (fc1) twice as wide.
        """
        if activation not in FEED_FORWARDS:
            raise ValueError(f"activation must be one of {FEED_FORWARDS}")
        self.activation = activation
        if activation == "swiglu":
            hidden_dim = swiglu_hidden_dim(embedding_dim, expansion_factor)
            self.fc1 = Linear(embedding_dim, 2 * hidden_dim)
        else:
            hidden_dim = embedding_dim * expansion_factor
            self.fc1 = Linear(embedding_dim, hidden_dim)
        self.fc2 = Linear(hidden_dim, embedding_dim)

    def forward(self, inputs: Tensor):
        output = self.fc1(inputs)
        if self.activation == "swiglu":
            output = output.swiglu()
        else:
            output = output.gelu()

        output = self.fc2(output)

        return output

    def parameters(self):
        return (self.fc1.parameters() + self.fc2.parameters())

    def __call__(self, inputs):
        return self.forward(inputs)
