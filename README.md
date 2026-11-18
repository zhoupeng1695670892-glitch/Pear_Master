# Pear_Master

Research implementation accompanying **Boundary-specific evidence reasoning and decision-preserving localization for on-tree appearance grading of Korla pears**.

The model grades the visible appearance of on-tree pears through local RGB evidence. A frozen grading teacher constructs a sufficient reference for each conditional grade boundary. The localization objective recomputes the grade distribution after continuous box coverage and combines the additional decision drift with DIoU.

## Implementation

| Component | Source | Role |
| --- | --- | --- |
| LSPR | `pear_grading/local_support.py` | Independent RGB patch sampling and shared local encoding |
| ICRE | `pear_grading/calibrated_evidence.py` | Fixed attribute anchors, type-protected role competition and exposure-response attenuation |
| BSER | `pear_grading/boundary_ordinal.py` | Fixed-support statistics, nonnegative boundary readout and conditional grade probabilities |
| Sufficient reference | `pear_grading/decision_preserving_loss.py` | Boundary-specific block deletion and union of retained subsets |
| DP-IoU | `pear_grading/decision_preserving_loss.py` | Frozen-head recomputation and decision-preserving box regression |
| Regional head and teacher | `pear_grading/pipeline_v3.py` | LSPR-ICRE-BSER composition and EMA reference construction |
| Detector adapter | `pear_grading/yolo_adapter_v3.py` | Dense detector assignment, original DFL and foreground loss integration |

`v3` identifies the implementation architecture. `V15` identifies the accompanying manuscript revision. The algorithm originates from implementation `0.3.0`. The current repository release is `Pear_Master 0.3.1`.

## Installation

Use Python 3.10 or newer and install a PyTorch build appropriate for your CPU or GPU environment. The standalone algorithm modules require PyTorch only.

```bash
python -m pip install -e ".[test]"
python -m pytest tests
```

The tests exercise local sampling, role competition, calibration gradients, monotone boundary statistics, sufficient references, coordinate gradients and detector-adapter contracts. Test fixtures use constructed tensors and detector substitutes. They are numerical and interface checks, not benchmark experiments.

## Repository layout

```text
Pear_Master/
  pear_grading/
  configs/pear_attributes.json
  examples/build_text_bank.py
  examples/train_step.py
  tests/
  pyproject.toml
  README.md
  UserGuide.md
  CITATION.cff
  LICENSE
  NOTICE.md
```

The package provides the regional head, loss, detector adapter, text-cache builder and a single-optimizer-step example. Dataset loading, a complete multi-epoch trainer, benchmark evaluation and trained checkpoints are supplied by the experiment environment. No manuscript, figures, datasets, performance tables, pretrained weights or third-party framework source is distributed here.

## Data and labels

The implemented regional head uses three labels: `0 = A`, `1 = B`, `2 = C`.

- **A:** intact, smooth visible skin; natural red blush is allowed.
- **B:** limited superficial damage or minor visible defects.
- **C:** pronounced damage, decay or insect damage; a small insect hole or localized decay also belongs to C.

`U` denotes an unjudgeable appearance and is outside the current three-grade training input. The default support is the valid rectangular sampling grid. It is not a fruit segmentation mask.

## Detector integration

The optional factory targets a separately installed YOLO-Master checkout with the image-text extension and the dense, non-end-to-end `TextGuideDetect` interface. It does not replace that checkout or install its dependencies.

Build the attribute and foreground caches with the real text encoder used in your experiment, then run the single-step integration example. Commands, tensor contracts, checkpoint handling and loss settings are in [UserGuide.md](UserGuide.md).

## Citation and license

The manuscript title and author information are recorded in [CITATION.cff](CITATION.cff). No publication DOI or repository URL is asserted in this release.

The original implementation in this repository is released under the MIT License. External frameworks, encoders, weights and datasets retain their own license terms. See [NOTICE.md](NOTICE.md).
