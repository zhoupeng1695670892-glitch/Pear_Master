from __future__ import annotations
import sys
from pathlib import Path
import torch
from .text_bank import AttributeTextBank, fingerprint

def build_yolo_master(vendor_root, config, attribute_bank, foreground_cache, *, scale='n', device='cpu', dim=128, max_rois=100, p2_index=2, p3_index=17, fusion=True, competition=True, interactions=True, detector_state=None, box_loss_mode='evidence', architecture='v3'):
    if architecture != 'v3':
        raise ValueError('This release supports architecture=v3 only')
    vendor_root = Path(vendor_root).resolve()
    if not (vendor_root / 'ultralytics' / '__init__.py').is_file():
        raise FileNotFoundError('vendor_root must contain the installed ultralytics source')
    sys.path.insert(0, str(vendor_root))
    import ultralytics
    if not Path(ultralytics.__file__).resolve().is_relative_to(vendor_root):
        raise RuntimeError('another ultralytics was already imported; start a clean process')
    from ultralytics.nn.tasks import WorldModel, yaml_model_load
    from ultralytics.nn.text_cache import apply_text_cache
    from ultralytics.cfg import get_cfg
    bank = AttributeTextBank.load(attribute_bank)
    foreground = torch.load(foreground_cache, map_location='cpu', weights_only=True)
    if foreground.get('attribute_bank_fingerprint') != fingerprint(bank.metadata):
        raise ValueError('foreground and attribute caches were built from different metadata')
    vector = foreground['text_feats']
    if vector.shape != (1, bank.embeddings.shape[-1]) or not torch.isfinite(vector).all():
        raise ValueError('foreground cache must contain exactly one finite pear text vector')
    cfg = yaml_model_load(str(config))
    cfg.update(scale=scale, text_dim=bank.embeddings.shape[-1])
    detector = WorldModel(cfg=cfg, ch=3, nc=1, verbose=False)
    detector.args = get_cfg(overrides={'task': 'detect', 'single_cls': False})
    if detector_state is not None:
        checkpoint = torch.load(detector_state, map_location='cpu', weights_only=True)
        state = checkpoint.get('state_dict', checkpoint)
        own = detector.state_dict()
        compatible = {k: v for k, v in state.items() if isinstance(v, torch.Tensor) and k in own and (own[k].shape == v.shape)}
        if not compatible:
            raise ValueError('no compatible detector weights found in detector_state')
        detector.load_state_dict(compatible, strict=False)
    apply_text_cache(detector, {'text_feats': vector})
    fixed_text = detector.txt_feats.detach()
    del detector.txt_feats
    detector.register_buffer('txt_feats', fixed_text)
    detector = detector.to(device)
    from .pipeline_v3 import PearGradingHeadV3
    from .yolo_adapter_v3 import YOLOMasterPearV3
    if not fusion:
        raise ValueError('The local RGB head has no P2/P3 feature-fusion setting')
    head = PearGradingHeadV3(bank, dim=dim, competition=competition, interactions=interactions)
    return YOLOMasterPearV3(detector, head, max_rois=max_rois, box_loss_mode=box_loss_mode).to(device)
