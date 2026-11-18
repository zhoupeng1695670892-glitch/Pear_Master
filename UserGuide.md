# User Guide

## 1. Scope and installation

This release contains the V3 algorithm implementation corresponding to the V15 manuscript method. The core modules can be imported without Ultralytics or a text-encoder installation. The optional detector factory uses a separate DLC-enabled YOLO-Master checkout.

Install from the repository root:

```bash
python -m pip install -e ".[test]"
python -m pytest tests
```

Python >= 3.10, PyTorch >= 2.1 and pytest >= 7 are declared dependencies. The release checks use Python 3.11 and PyTorch 2.9.1 on CPU. Choose a CUDA-compatible PyTorch installation separately for GPU work.

## 2. Method-to-code mapping

| Manuscript section | Implementation | Main interface |
| --- | --- | --- |
| 3.2 | `local_support.py` | `LocalSupportPatchRepresentation` |
| 3.3 | `calibrated_evidence.py`, `protected_race.py`, `race.py` | `InterventionCalibratedRoleEvidence` |
| 3.4 | `boundary_ordinal.py` | `BoundaryEvidenceOrdinal` |
| 3.5 | `decision_preserving_loss.py` | `BlockSufficiencySelector`, `FrozenDecisionReference` |
| 3.6 | `decision_preserving_loss.py` | `DecisionPreservingIoULoss` |
| 3.7-3.8 | `pipeline_v3.py`, `yolo_adapter_v3.py` | `PearGradingHeadV3`, `DecisionEvidenceTeacher`, `YOLOMasterPearV3` |

`detail.py`, `pipeline.py`, `yolo_adapter.py` and `evidence_iou.py` provide the sampling, EMA, grouped grade loss, dense candidate processing and geometric operations used by the current implementation. They are local dependencies rather than additional claimed modules.

## 3. Fixed attribute text

`configs/pear_attributes.json` specifies nine attributes with two prompts each. The roles are two normal attributes, four damage types and three nuisance attributes. The same dictionary is shared across grades A/B/C. These attributes do not change the detector class count.

The foreground prompt is `a photo of a pear growing on a tree`. Attribute embeddings and the one-class foreground vector are stored separately. Cache metadata contains the prompts, encoder information and fingerprints.

Run the following from the repository root after installing the image-text extension in your own YOLO-Master checkout:

```bash
python -m examples.build_text_bank --vendor-root /path/to/YOLO-Master --model-path /path/to/weights/tips_v2_oss_b14_text.ts --tokenizer-path /path/to/weights/tokenizer.model --encoder tips --output-dir runs/text_bank
```

On Windows, use the corresponding drive paths. The command creates `attributes.pt`, `foreground.pt` and `metadata.json`. The optional encoder integration requires the dependencies and device supported by the external encoder. Real encoder files must be provided; this repository does not download or substitute text embeddings.

The standalone `encode_bank` function also accepts a caller-supplied text-encoding callable returning `[total_prompts, text_dimension]`.

## 4. Standalone regional grading

The regional head can be used with boxes from any external source that satisfies the input contract.

| Input | Shape | Meaning |
| --- | --- | --- |
| `images` | `[B, 3, H, W]` | Floating-point RGB in `[0, 1]` |
| `boxes` | `[R, 4]` | Pixel-space `xyxy` coordinates |
| `batch_indices` | `[R]` | Integer image index for each region |
| `support` | `[R, 28, 28]` | Optional fixed observation weights in `[0, 1]` |

All active tensors must be on compatible devices. `support=None` uses unit weights on valid regions. Support remains unchanged during evidence deletion and coverage recomputation. Regions with no valid support are excluded from grade supervision.

```python
import torch
from pear_grading.text_bank import AttributeTextBank
from pear_grading.pipeline_v3 import PearGradingHeadV3

device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
bank = AttributeTextBank.load("runs/text_bank/attributes.pt")
head = PearGradingHeadV3(bank).to(device)
```

In an application that provides `images`, `boxes` and `batch_indices`, call `output = head(images, boxes, batch_indices)`. The output includes `p` and `logp` with shape `[R, 3]`, `evidence` with shape `[R, 4, 28, 28]`, the fixed support, validity and intermediate local/role/ordinal outputs.

Load a matching regional-head state dictionary before making learned predictions. The constructor alone creates randomly initialized visual components. A full detector-wrapper checkpoint has a different state-dictionary structure and must be loaded into its matching wrapper.

## 5. Teacher reference and localization

Construct `DecisionEvidenceTeacher(head, decay=0.99)` and call it with images, clipped in-bounds GT boxes, image indices and integer A/B/C labels. It returns `(reference, decision_loss, diagnostics)`.

The returned loss and reference belong to the same frozen BSER snapshot. Given matched predicted boxes, their target boxes and a global GT index for every positive detection, call:

```python
loss_box = decision_loss(
    matched_predictions,
    matched_targets,
    reference,
    gt_indices=matched_global_gt_indices,
    evidence_strength=1.0,
)
```

The application supplies these tensors. `matched_global_gt_indices` maps each positive prediction to a row in the reference bank across the whole batch. An image-local GT index is insufficient. Coordinates must use the same scale for prediction and target.

The decision term is the additional full-teacher-to-covered KL relative to the full-teacher-to-reference KL. It is not the KL from reference to covered output. The second conditional path is weighted by the full teacher's probability of entering the damaged branch. Coverage has coordinate gradients while evidence, support, reference masks, teacher parameters and the training gate are detached.

Setting `evidence_strength=0` gives the DIoU objective. The current wrapper still builds a reference in `box_loss_mode="evidence"`, even at zero strength, so this setting alone is not a reference-free DIoU timing implementation. `box_loss_mode="native"` uses the external detector's original box criterion.

## 6. Dense detector adapter

`build_yolo_master` requires a separately installed image-text checkout with the inspected dense `TextGuideDetect` dictionary contract. Raw detector outputs must contain `boxes`, `scores` and `feats`; the adapter decodes them using the detector strides. It targets the audited v8.4.101-style criterion contract, including assigner, box loss, DFL and foreground terms. A stock Ultralytics installation or an end-to-end output head is not a drop-in substitute.

The wrapper retains the original A/B/C labels for grading and creates a temporary single-class label view for detection. It expects the following training batch:

| Key | Shape | Contract |
| --- | --- | --- |
| `img` | `[B, 3, H, W]` | RGB float in `[0, 1]` |
| `bboxes` | `[G, 4]` | Normalized `xywh` |
| `batch_idx` | `[G]` | Nondecreasing image indices |
| `cls` | `[G]` or `[G, 1]` | Grade IDs `0`, `1`, `2` |
| `observation_support` | `[G, 28, 28]` | Optional fixed GT-grid support |

Use `single_cls=False` in the data loader. The present adapter does not implement mixed A/B/C/U supervision. Optional `attribute_targets` and `attribute_known` are supported for explicitly labelled auxiliary supervision; leave both absent for the manuscript's grade-only training configuration.

The wrapper's `forward` method returns predicted boxes, image indices, grading outputs and foreground-weighted grade scores. Normal inference uses a foreground threshold of 0.05, class-agnostic NMS at 0.6 and at most 100 regions. Its pre-NMS budget is five times `max_rois`.

For the manuscript's AP protocol, an experiment-specific exporter must use the specified lower threshold and fixed candidate budget. The current wrapper's defaults should not be reported as that exporter. A 100-versus-300 capacity comparison requires one cached candidate ordering before final truncation.

## 7. Single-step integration example

Prepare a genuine data-loader batch using the contract above and save it as a tensor dictionary. Then run:

```bash
python -m examples.train_step --vendor-root /path/to/YOLO-Master --config /path/to/YOLO-Master/yolo-master-ov.yaml --attribute-bank runs/text_bank/attributes.pt --foreground-cache runs/text_bank/foreground.pt --batch /path/to/one_batch.pt --device cuda:0 --architecture v3 --evidence-strength 1 --output runs/train_step.pt
```

`--detector-state` optionally loads a weights-only-compatible detector state dictionary, retaining only matching names and tensor shapes. The example runs one AdamW update, then updates the EMA teacher and saves the wrapper state, optimizer state, arguments and step number. Its learning rate is an integration-test setting, not the manuscript's full training schedule.

For an external training loop, use the following sequence after building the wrapper and optimizer:

```python
model.train()
optimizer.zero_grad(set_to_none=True)
loss, logs = model.loss(batch, evidence_strength=1.0, include_gt_rois=True)
loss.backward()
optimizer.step()
model.update_teacher()
```

Under mixed precision, update the teacher only when the optimizer update succeeds. The example does not add an automatic warm-up, epoch scheduler, validation selector or resume protocol. These belong to the caller's complete training loop.

## 8. Default algorithm settings

| Setting | Value |
| --- | --- |
| Grade IDs | A/B/C = 0/1/2 |
| Local grid | 28 x 28 |
| Samples per cell | 4 x 4 RGB sites |
| Token dimension | 128 |
| Local encoder | Linear(48,128), SiLU, Linear(128,128), LayerNorm(128) |
| Damage channels | 4 |
| Response levels | 0, 0.25, 0.5, 0.75 |
| Upper-tail fractions | 0.01, 0.05, 0.20 |
| BSER statistics | 98 |
| Conditional boundaries | 2 |
| Training exposure gains | 0.9, 1.1 |
| Maximum evidence attenuation | 0.5 |
| EMA decay | 0.99 |
| Conditional KL tolerance | 0.01 |
| Deletion block size | 4 x 4 grid cells |
| Blocks per boundary | 49 |
| Teacher confidence gate | 0.5 and correct GT grade |
| Coordinate recomputation chunk | 64 boxes |
| Grade NLL coefficient | 1.0 |
| Calibration MSE coefficient | 0.1 |
| Effective consistency coefficient | 0.01 |
| DP-IoU strength | 1.0 |

In the adapter, the effective consistency coefficient is `calibration_gain * consistency_gain`, which defaults to `0.1 * 0.1`. Default support is the valid grid and stays fixed throughout deletion and coverage. The conditional probabilities combine as `p(A)=1-a1`, `p(B)=a1*(1-a2)` and `p(C)=a1*a2`.

## 9. Reproducibility scope

The public package contains the algorithm and adapter code, meaningful numerical tests and integration examples. Reproducing manuscript experiments additionally requires the original experiment runner, frozen dataset split, real text caches, model initialization and trained checkpoints. These assets are not embedded in this source release. Test outputs should be described as software validation rather than measured detection accuracy.

The four core operators retain their original computation. Historical V1/V2 architectures and writing/review assets have been removed from this manuscript-specific package. Shared operations needed by V3 remain included. Source comments and docstrings have been removed; interface documentation is maintained in this guide.
