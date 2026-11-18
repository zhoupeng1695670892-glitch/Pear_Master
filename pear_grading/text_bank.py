from __future__ import annotations
import hashlib
import json
from pathlib import Path
from typing import Callable
import torch
from torch import Tensor, nn

def fingerprint(metadata: dict) -> str:
    encoded = json.dumps(metadata, sort_keys=True, ensure_ascii=False, separators=(',', ':')).encode()
    return hashlib.sha256(encoded).hexdigest()

def file_sha256(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()

class AttributeTextBank(nn.Module):

    def __init__(self, embeddings: Tensor, roles: Tensor, prompt_valid: Tensor | None=None, metadata: dict | None=None):
        super().__init__()
        if embeddings.ndim != 3 or min(embeddings.shape) < 1:
            raise ValueError('embeddings must be nonempty [K,P,D]')
        if roles.shape != (embeddings.shape[0],) or not ((roles >= 0) & (roles <= 2)).all():
            raise ValueError('roles [K]: 0=normal, 1=damage, 2=nuisance')
        valid = torch.ones(embeddings.shape[:2], dtype=torch.bool, device=embeddings.device) if prompt_valid is None else prompt_valid.bool()
        if valid.shape != embeddings.shape[:2] or not valid.any(1).all():
            raise ValueError('each attribute needs at least one valid prompt')
        if not torch.isfinite(embeddings[valid]).all() or (embeddings[valid].norm(dim=-1) <= 0).any():
            raise ValueError('valid text vectors must be finite and nonzero')
        if not (roles == 1).any():
            raise ValueError('at least one damage attribute is required')
        self.register_buffer('embeddings', torch.where(valid[..., None], embeddings.detach().float(), 0).clone())
        self.register_buffer('roles', roles.detach().long().clone())
        self.register_buffer('prompt_valid', valid.detach().clone())
        self.metadata = dict(metadata or {})

    @property
    def damage_indices(self) -> Tensor:
        return torch.where(self.roles == 1)[0]

    def get_extra_state(self):
        return self.metadata

    def set_extra_state(self, state):
        self.metadata = state

    def save(self, path: str | Path):
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        torch.save({'embeddings': self.embeddings.cpu(), 'roles': self.roles.cpu(), 'prompt_valid': self.prompt_valid.cpu(), 'metadata': self.metadata, 'fingerprint': fingerprint(self.metadata)}, path)

    @classmethod
    def load(cls, path: str | Path, expected_metadata: dict | None=None):
        item = torch.load(path, map_location='cpu', weights_only=True)
        if fingerprint(item['metadata']) != item['fingerprint']:
            raise ValueError('text bank metadata fingerprint mismatch')
        if expected_metadata is not None and fingerprint(expected_metadata) != item['fingerprint']:
            raise ValueError('stale text bank: prompts/encoder/tokenizer/template/version changed')
        return cls(item['embeddings'], item['roles'], item['prompt_valid'], item['metadata'])

def encode_bank(attributes: list[dict], encode_text: Callable[[list[str]], Tensor], encoder_metadata: dict) -> AttributeTextBank:
    role_ids = {'normal': 0, 'damage': 1, 'nuisance': 2}
    if not attributes or any((not a.get('prompts') for a in attributes)):
        raise ValueError('attributes must contain nonempty prompts')
    prompts = [p for a in attributes for p in a['prompts']]
    with torch.no_grad():
        encoded = encode_text(prompts).detach().float().cpu()
    if encoded.ndim != 2 or encoded.shape[0] != len(prompts):
        raise ValueError('encoder must return [total_prompts,D]')
    k, pmax = (len(attributes), max((len(a['prompts']) for a in attributes)))
    embeddings = torch.zeros(k, pmax, encoded.shape[-1])
    valid = torch.zeros(k, pmax, dtype=torch.bool)
    offset = 0
    for index, attribute in enumerate(attributes):
        size = len(attribute['prompts'])
        embeddings[index, :size] = encoded[offset:offset + size]
        valid[index, :size] = True
        offset += size
    metadata = {'format_version': 1, 'attributes': attributes, 'encoder': encoder_metadata}
    return AttributeTextBank(embeddings, torch.tensor([role_ids[a['role']] for a in attributes]), valid, metadata)
