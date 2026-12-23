import torch

# This is the wrapper


from src.models.GATr.Gatr_gamma_pi0 import GATrGammaPi0Classifier


class GraphTransformerNetWrapper(torch.nn.Module):
    def __init__(self, args, dev, **kwargs) -> None:
        super().__init__()  # constructor of parent class
        self.mod = GATrGammaPi0Classifier(args, dev, **kwargs)

    def forward(self, g, step_count):
        return self.mod(g, step_count)


def get_model(data_config, args, dev, **kwargs):
    print("Model options: ", kwargs)
    model = GraphTransformerNetWrapper(args, dev, **kwargs)

    model_info = {}

    return model, model_info


