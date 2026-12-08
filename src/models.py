"""Pre-trained models for the CNN vs ViT robustness study.

load_model(name) returns a frozen model on DEVICE plus the normalisation mean/std from the model's own
configuration. By default the classifier is removed (pooled features, for the linear probe on CIFAR-10 and
Oxford-IIIT Pet); with_head=True keeps the original 1000-class ImageNet head (for ImageNet, no probe).

Only mean/std come from each model. Geometry is the same for every model (224x224, see src/evaluate.py);
timm's own evaluation geometry (e.g. 288 px and bicubic for resnet50.a1_in1k) is deliberately not used.

Drafted with the assistance of Claude (Anthropic); to be reviewed and tested by the authors.
"""
import torch

DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

# name -> source, weights, pooled feature dimension, published ImageNet top-1 at 224x224 (%)
MODELS = {
    'resnet50_tv_v1':   {'source': 'torchvision', 'weights': 'ResNet50_Weights.IMAGENET1K_V1',
                         'feature_dim': 2048, 'imagenet_top1': 76.13},
    'resnet50_timm_a1': {'source': 'timm', 'weights': 'resnet50.a1_in1k',
                         'feature_dim': 2048, 'imagenet_top1': 80.4},
    'deit_small':       {'source': 'timm', 'weights': 'deit_small_patch16_224.fb_in1k',
                         'feature_dim': 384, 'imagenet_top1': 79.8},
    # Smaller CNN / ViT pair, disabled for now (uncomment here and in load_model to use them):
    # 'resnet18_tv_v1':   {'source': 'torchvision', 'weights': 'ResNet18_Weights.IMAGENET1K_V1',
    #                      'feature_dim': 512, 'imagenet_top1': 69.76},
    # 'deit_tiny':        {'source': 'timm', 'weights': 'deit_tiny_patch16_224.fb_in1k',
    #                      'feature_dim': 192, 'imagenet_top1': 72.2},
}


def load_model(name, with_head=False):
    """(frozen model on DEVICE, mean, std).

    with_head=False: classifier removed, output = pooled features (B, feature_dim).
      - torchvision ResNets: model.fc = Identity -> global-average-pooled features.
      - timm models: num_classes=0 -> ResNet: global-average-pooled features;
        DeiT: the CLS token after the final LayerNorm (timm's global_pool='token').
    with_head=True: original classifier kept, output = 1000 ImageNet logits.
    """
    if name not in MODELS:
        raise ValueError(f"Unknown model {name!r}; choose from {list(MODELS)}")
    info = MODELS[name]

    if info['source'] == 'torchvision':
        from torchvision.models import resnet50, ResNet50_Weights
        # from torchvision.models import resnet18, ResNet18_Weights          # disabled: resnet18_tv_v1
        arch, weights = {'resnet50_tv_v1': (resnet50, ResNet50_Weights.IMAGENET1K_V1),   # explicit V1: DEFAULT = V2
                         # 'resnet18_tv_v1': (resnet18, ResNet18_Weights.IMAGENET1K_V1),  # disabled
                         }[name]
        model = arch(weights=weights)
        if not with_head:
            model.fc = torch.nn.Identity()
        mean, std = weights.transforms().mean, weights.transforms().std
    else:
        import timm
        kwargs = {} if with_head else {'num_classes': 0}
        model = timm.create_model(info['weights'], pretrained=True, **kwargs)
        cfg = timm.data.resolve_model_data_config(model)
        mean, std = cfg['mean'], cfg['std']          # only mean/std; size, interpolation and crop are ours

    model = model.eval().requires_grad_(False).to(DEVICE)
    return model, tuple(mean), tuple(std)
