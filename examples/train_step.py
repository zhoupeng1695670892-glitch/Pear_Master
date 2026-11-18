from __future__ import annotations
import argparse
import json
from pathlib import Path
import torch
from pear_grading.integration import build_yolo_master

def main():
    parser = argparse.ArgumentParser(description='Run one V3 optimizer step from a saved real detection batch.')
    for name in ('vendor-root', 'config', 'attribute-bank', 'foreground-cache', 'batch'):
        parser.add_argument('--' + name, required=True)
    parser.add_argument('--detector-state')
    parser.add_argument('--device', default='cuda:0')
    parser.add_argument('--evidence-strength', type=float, default=1.0)
    parser.add_argument('--architecture', choices=['v3'], default='v3')
    parser.add_argument('--box-loss-mode', choices=['native', 'evidence'], default='evidence')
    parser.add_argument('--output', default='runs/train_step.pt')
    args = parser.parse_args()
    if args.device.startswith('cuda') and (not torch.cuda.is_available()):
        raise RuntimeError('requested CUDA is unavailable; correct the GPU environment first')
    model = build_yolo_master(args.vendor_root, args.config, args.attribute_bank, args.foreground_cache, device=args.device, detector_state=args.detector_state, box_loss_mode=args.box_loss_mode, architecture=args.architecture).train()
    batch = torch.load(args.batch, map_location=args.device, weights_only=True)
    if batch['img'].dtype == torch.uint8:
        batch['img'] = batch['img'].float() / 255.0
    if batch['img'].min() < 0 or batch['img'].max() > 1:
        raise ValueError('RGB image batch must be normalized to [0,1]')
    optimizer = torch.optim.AdamW((p for p in model.parameters() if p.requires_grad), lr=0.0001)
    optimizer.zero_grad(set_to_none=True)
    loss, metrics = model.loss(batch, evidence_strength=args.evidence_strength)
    if not torch.isfinite(loss):
        raise RuntimeError('non-finite loss; no optimizer step performed')
    loss.backward()
    torch.nn.utils.clip_grad_norm_(model.parameters(), 10.0, error_if_nonfinite=True)
    optimizer.step()
    model.update_teacher()
    path = Path(args.output)
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({'state_dict': model.state_dict(), 'optimizer': optimizer.state_dict(), 'config': vars(args), 'step': 1}, path)
    print(json.dumps({'loss': float(loss.detach()), 'grade_nll': float(metrics['grade_nll']), 'grade_rois': metrics['num_grade_rois'], 'checkpoint': str(path.resolve())}))
    model.close()
if __name__ == '__main__':
    main()
