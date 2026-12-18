import torch
import torch.nn as nn

class HousePriceMLP(nn.Module):
    def __init__(self, in_features: int, hidden_dims: list[int], dropout: float = 0.0):
        super().__init__()
        layers=[]
        prev_dim = in_features

        for h in hidden_dims:
            layers.append(nn.Linear(prev_dim, h))
            layers.append(nn.ReLU())
            if dropout > 0:
                layers.append(nn.Dropout(dropout))
            prev_dim = h

        layers.append(nn.Linear(prev_dim, 1))
        self.net = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)

def init_weights(model: nn.Module) -> None:
    linear_layers = [m for m in model.modules() if isinstance(m, nn.Linear)]

    for layer in linear_layers[:-1]:
        nn.init.kaiming_normal_(layer.weight, nonlinearity="relu")
        nn.init.zeros_(layer.bias)

    output_layer = linear_layers[-1]
    nn.init.xavier_normal_(output_layer.weight)
    nn.init.zeros_(output_layer.bias)

if __name__ == "__main__":
    dummy_x = torch.randn(128, 502)

    #Testing the Linear baseline
    linear_model = HousePriceMLP(in_features=502, hidden_dims=[], dropout=0.0)
    init_weights(linear_model)
    linear_model.eval()
    out_linear = linear_model(dummy_x)
    print("Linear model:\n", linear_model)
    print("Linear output shape:", out_linear.shape)

    #Test an MLP configuration
    mlp_model = HousePriceMLP(in_features=502, hidden_dims=[128, 64], dropout=0.2)
    init_weights(mlp_model)
    mlp_model.eval()
    out_mlp = mlp_model(dummy_x)
    print("\nMLP model:\n", mlp_model)
    print("MLP output shape:", out_mlp.shape)
