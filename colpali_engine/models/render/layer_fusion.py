import torch
from torch import nn
from transformers import initialization as init


class ScalarLayerMix(nn.Module):
    def __init__(self, num_layers: int, init: str = "last_dominant", init_alpha: float = 1.0):
        super().__init__()
        if num_layers < 2:
            raise ValueError(
                "ScalarLayerMix needs at least two layers: softmax over a single weight is constant, "
                "so its parameter would never receive a gradient"
            )
        if init_alpha < 0:
            raise ValueError("init_alpha must be non-negative")

        self.num_layers = num_layers
        self.init = init
        self.init_alpha = float(init_alpha)
        if init not in {"uniform", "last_dominant"}:
            raise ValueError("layer fusion init must be either 'uniform' or 'last_dominant'")
        self.weights = nn.Parameter(torch.empty(num_layers, dtype=torch.float32))
        self.reset_parameters()

    def reset_parameters(self) -> None:
        with torch.no_grad():
            if self.init == "uniform":
                self.weights.zero_()
            else:
                self.weights.copy_(
                    torch.arange(self.num_layers, dtype=self.weights.dtype, device=self.weights.device)
                    * self.init_alpha
                )

    def forward(self, hidden_states: list[torch.Tensor]) -> torch.Tensor:
        if len(hidden_states) != self.num_layers:
            raise ValueError(f"Expected {self.num_layers} hidden states, got {len(hidden_states)}")
        stacked_states = torch.stack(hidden_states, dim=0)
        weights = torch.softmax(self.weights, dim=0).to(dtype=stacked_states.dtype, device=stacked_states.device)
        return (stacked_states * weights.view(-1, 1, 1, 1)).sum(dim=0)


class MLPLayerFusion(nn.Module):
    def __init__(self, num_layers: int, hidden_size: int, mlp_ratio: float = 1.0):
        super().__init__()
        if num_layers < 2:
            raise ValueError(
                "MLPLayerFusion needs at least two layers: a single layer is not a fusion, "
                "so fusing only the final hidden state means no fusion head at all"
            )
        if hidden_size <= 0:
            raise ValueError("hidden_size must be strictly positive")
        if mlp_ratio <= 0:
            raise ValueError("hidden_fusion_mlp_ratio must be strictly positive")

        self.num_layers = num_layers
        self.hidden_size = hidden_size
        self.mlp_ratio = float(mlp_ratio)
        self.fusion_hidden_size = max(1, int(hidden_size * self.mlp_ratio))
        # Only the last selected state has passed the backbone's final norm; the others are raw
        # residual streams at several times its scale and would dominate the concatenation.
        self.layer_norms = nn.ModuleList(nn.RMSNorm(hidden_size, eps=1e-6) for _ in range(num_layers))
        self.input_proj = nn.Linear(num_layers * hidden_size, self.fusion_hidden_size)
        self.activation = nn.GELU()
        self.output_proj = nn.Linear(self.fusion_hidden_size, hidden_size)
        self.reset_parameters()

    def reset_parameters(self) -> None:
        init.zeros_(self.output_proj.weight)
        init.zeros_(self.output_proj.bias)

    def forward(self, hidden_states: list[torch.Tensor]) -> torch.Tensor:
        if len(hidden_states) != self.num_layers:
            raise ValueError(f"Expected {self.num_layers} hidden states, got {len(hidden_states)}")
        normed = [norm(hidden_state) for norm, hidden_state in zip(self.layer_norms, hidden_states)]
        return self.output_proj(self.activation(self.input_proj(torch.cat(normed, dim=-1))))