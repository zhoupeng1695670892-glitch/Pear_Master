from __future__ import annotations
import argparse
import json
import sys
from pathlib import Path
import torch
from pear_grading.text_bank import encode_bank, file_sha256, fingerprint

def digest_path(path):
    path = Path(path).resolve()
    if path.is_file():
        return {'file': path.name, 'sha256': file_sha256(path)}
    if path.is_dir():
        return {str(p.relative_to(path)): file_sha256(p) for p in sorted(path.rglob('*')) if p.is_file()}
    raise FileNotFoundError(path)

def main():
    parser = argparse.ArgumentParser(description='Build real text caches using an installed text encoder.')
    parser.add_argument('--vendor-root', required=True)
    parser.add_argument('--model-path', required=True)
    parser.add_argument('--tokenizer-path')
    parser.add_argument('--encoder', choices=['mobileclip', 'tips', 'siglip2', 'pe'], required=True)
    parser.add_argument('--attributes', default='configs/pear_attributes.json')
    parser.add_argument('--output-dir', default='runs/text_bank')
    args = parser.parse_args()
    root = Path(args.vendor_root).resolve()
    sys.path.insert(0, str(root))
    import ultralytics
    if not Path(ultralytics.__file__).resolve().is_relative_to(root):
        raise RuntimeError('wrong ultralytics installation imported')
    from ultralytics.nn.text_cache import encode_text_prompts
    spec = json.loads(Path(args.attributes).read_text(encoding='utf-8'))
    attributes = spec['attributes']
    prompts = [p for a in attributes for p in a['prompts']]
    foreground_prompt = 'a photo of a pear growing on a tree'
    encoded = encode_text_prompts(prompts + [foreground_prompt], args.model_path, args.tokenizer_path, args.encoder).detach().cpu()
    metadata = {'type': args.encoder, 'weights': digest_path(args.model_path), 'tokenizer': digest_path(args.tokenizer_path) if args.tokenizer_path else None, 'implementation': file_sha256(sys.modules[encode_text_prompts.__module__].__file__), 'torch': str(torch.__version__), 'foreground_prompt': foreground_prompt}
    bank = encode_bank(attributes, lambda texts: encoded[:-1], metadata)
    output = Path(args.output_dir)
    output.mkdir(parents=True, exist_ok=True)
    bank.save(output / 'attributes.pt')
    torch.save({'text_feats': encoded[-1:], 'prompt': foreground_prompt, 'attribute_bank_fingerprint': fingerprint(bank.metadata)}, output / 'foreground.pt')
    (output / 'metadata.json').write_text(json.dumps(bank.metadata, ensure_ascii=False, indent=2), encoding='utf-8')
    print(f'Saved {len(attributes)} attributes and ONE foreground class to {output.resolve()}')
if __name__ == '__main__':
    main()
