

def load_train_model(args, dev):
    from src.models.GATr.Gatr_pf_e_binary import ExampleWrapper as GravnetModel
    model = GravnetModel.load_from_checkpoint(
        args.load_model_weights, args=args, dev=0, map_location=dev,strict=False)
    return model 


def load_test_model(args, dev):
    from src.models.GATr.Gatr_pf_e_binary import ExampleWrapper as GravnetModel
    model = GravnetModel.load_from_checkpoint(
        args.load_model_weights, args=args, dev=0, map_location=dev, strict=False
    )
    return model 

