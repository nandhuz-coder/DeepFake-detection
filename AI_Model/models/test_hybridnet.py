import torch
from hybridnet import HybridNet


def main():
    model = HybridNet()

    print("\n===== HYBRIDNET MODEL SUMMARY =====")
    print(model)

    total_params = sum(
        p.numel() for p in model.parameters()
    )

    print("\nTotal parameters:", total_params)

    x = torch.randn(1, 3, 224, 224)

    model.eval()

    with torch.no_grad():
        features = model(x)

    print("Input shape:", x.shape)
    print("Feature shape:", features.shape)
    print("Output finite:", torch.isfinite(features).all().item())


if __name__ == "__main__":
    main()