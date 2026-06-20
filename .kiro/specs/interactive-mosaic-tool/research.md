# Research & Design Decisions

## Summary
- **Feature**: `interactive-mosaic-tool`
- **Discovery Scope**: New Feature (greenfield desktop GUI application)
- **Key Findings**:
  - SAM (ViT-B) cleanly separates into a heavy **image encoder** (run once per image) and a lightweight **mask decoder** (run per click). This split is the foundation for responsive interactive segmentation and directly satisfies the "reuse embedding for refinement" requirement (9.2).
  - X-AnyLabeling — the explicit UX reference — is built on **PyQt/PySide + onnxruntime**, exporting SAM to ONNX and caching the per-image embedding. This is a proven, dependency-light stack with no training component required.
  - The SAM **ONNX decoder contract** is standardized (`image_embeddings`, `point_coords`, `point_labels`, `mask_input`, `has_mask_input`, `orig_im_size`), with `point_labels` encoding positive (1) / negative (0) / padding (-1). This contract drives the segmentation interface and refinement semantics (Req 3, 4).

## Research Log

### Interactive segmentation model: SAM ViT-B
- **Context**: The requirements mandate SAM (ViT-B)-class point-prompt segmentation producing contour-following masks.
- **Sources Consulted**: facebookresearch/segment-anything README; Kornia SAM docs; Roboflow "How to use SAM"; survey "On Efficient Variants of Segment Anything Model".
- **Findings**:
  - SAM = image encoder (ViT-B, ~91M params) + prompt encoder + mask decoder.
  - Encoder produces a `(1, 256, 64, 64)` image embedding from a 1024×1024 preprocessed image (long side resized to 1024, padded).
  - Decoder consumes the embedding + encoded point prompts and returns masks at original resolution plus IoU quality scores and `(1,1,256,256)` low-res mask logits.
  - Decoder is lightweight enough to run interactively on CPU; encoder is the expensive step (seconds on CPU, sub-second on GPU).
- **Implications**: Architecture must compute the embedding once per loaded image (asynchronously) and cache it; every click only re-runs the decoder. Confirms separation between an `ImageEncoder` step and a per-click `MaskPredictor`.

### ONNX decoder I/O contract
- **Context**: Need a precise, type-safe interface for the segmentation component.
- **Sources Consulted**: SAM repo ONNX export notebook conventions; X-AnyLabeling `efficientvit_sam.py` encoder/decoder usage.
- **Findings** (standard exported SAM decoder):
  - Inputs: `image_embeddings (1,256,64,64) f32`, `point_coords (1,N,2) f32` in the 1024-resized coordinate frame, `point_labels (1,N) f32`, `mask_input (1,1,256,256) f32`, `has_mask_input (1,) f32`, `orig_im_size (2,) f32 = [H, W]`.
  - `point_labels`: `1` = positive (foreground), `0` = negative (background), `-1` = padding, `2`/`3` = box corners (unused here).
  - Outputs: `masks` (upscaled to original size, thresholded at logit 0), `iou_predictions`, `low_res_masks` (feedable back as `mask_input` to stabilize refinement).
- **Implications**: Positive points map to label 1 (left-click), negative to label 0 (right-click). Coordinates must be transformed from image pixel space to the 1024-resized space before decoding. Low-res mask can be reused across refinement clicks to improve stability.

### GUI stack and reference architecture
- **Context**: Need a cross-platform desktop GUI with canvas interaction (click, zoom, pan) and overlay rendering, matching the X-AnyLabeling experience.
- **Sources Consulted**: X-AnyLabeling repo (PyQt6 + onnxruntime); embedding-cache feature request (issue #1127).
- **Findings**:
  - X-AnyLabeling uses PyQt6 + onnxruntime and caches encoder embeddings to speed up annotation — validating both the framework and the caching strategy.
  - `QGraphicsView`/`QGraphicsScene` is the idiomatic Qt approach for an interactive image canvas with overlays, markers, and zoom/pan.
- **Implications**: Adopt **PySide6** (official Qt for Python, LGPL — friendlier licensing than PyQt6 GPL/commercial) with a `QGraphicsView` canvas. Run encoder/decoder inference on a worker thread (`QThread`/`QThreadPool`) to keep the UI responsive (Req 9.1).

### Mosaic (pixelation) and masked compositing
- **Context**: Apply a mosaic only within an arbitrary mask region (Req 5, 6).
- **Sources Consulted**: Standard OpenCV/NumPy image-processing practice.
- **Findings**:
  - Mosaic = downscale region by `1/block` then upscale with nearest-neighbor interpolation, producing blocky output.
  - Masked compositing: `result = where(mask, mosaicked, original)` constrains the effect to the mask exactly (Req 5.6).
- **Implications**: A pure NumPy/OpenCV `MosaicProcessor` with no model dependency. Block size is a user-controlled parameter (Req 6).

## Architecture Pattern Evaluation

| Option | Description | Strengths | Risks / Limitations | Notes |
|--------|-------------|-----------|---------------------|-------|
| Layered + MVC-ish (selected) | UI layer (Qt views) → Application/Controller (session state, orchestration) → Domain services (segmentation, mosaic, image I/O) | Clear dependency direction; testable domain core independent of Qt; matches small-team single-app scope | Requires disciplined threading boundary between UI and inference | Fits greenfield single-process desktop app |
| Hexagonal / Ports & Adapters | Abstract ports for model + storage, adapters for ONNX/OpenCV | Maximum swappability of model backend | Over-engineered for one app, one model family | Partial benefit captured via a `SegmentationBackend` interface |
| Plugin/event-bus | Loosely coupled components over an event bus | Extensible | Unjustified complexity for this scope | Rejected |

## Design Decisions

### Decision: PySide6 + onnxruntime + NumPy/OpenCV stack
- **Context**: Need cross-platform GUI, SAM inference without a training stack, and fast array image ops.
- **Alternatives Considered**:
  1. PyQt6 — same capability but GPL/commercial licensing.
  2. PyTorch `segment-anything` runtime — heavier dependency, slower cold start, GPU-centric.
  3. Tkinter/Dear PyGui — weaker canvas/overlay ergonomics.
- **Selected Approach**: PySide6 for GUI (`QGraphicsView` canvas), onnxruntime for SAM ViT-B encoder+decoder ONNX models, NumPy + OpenCV for image I/O and mosaic.
- **Rationale**: Mirrors the proven X-AnyLabeling stack, LGPL licensing, lightweight inference, strong typing via Python type hints + numpy typing.
- **Trade-offs**: Requires shipping/locating ONNX weights; onnxruntime CPU latency for the encoder is seconds — mitigated by async compute + progress indicator and embedding cache.
- **Follow-up**: Confirm bundled vs. user-provided model weights path during implementation; optionally support `onnxruntime-gpu`.

### Decision: Encoder embedding cached on the original image; decoder re-run per click
- **Context**: Req 9.2 requires refinement without recomputing the embedding; Req 2 requires a ready/busy lifecycle.
- **Selected Approach**: On image load, asynchronously compute and cache the `(1,256,64,64)` embedding **of the original image**. Each positive/negative click runs only the decoder using the cached embedding and the accumulated point set, optionally feeding back the previous low-res mask. The embedding is never invalidated during a session (see deferred-compositing decision).
- **Rationale**: Keeps interaction near-instant after initial encode; aligns with SAM's design and X-AnyLabeling's caching.
- **Trade-offs**: Segmentation always operates on the clean original (not on already-mosaicked pixels). This is acceptable and arguably desirable — masks follow the true object contours regardless of prior mosaics.
- **Follow-up**: None; superseded by the deferred-compositing decision below which removes the re-encode concern.

### Decision: Deferred (non-destructive) mosaic compositing
- **Context**: Design review Critical Issue 1 — eagerly flattening each mosaic into a "working image" would mutate pixels and force a multi-second encoder re-run after every Space press, breaking the multi-region workflow's responsiveness (Req 9.1/9.2).
- **Alternatives Considered**:
  1. Eager flatten + re-encode after each apply — simple, but multi-second stall per mosaic.
  2. Eager flatten + lazy re-encode on next click — defers the stall but still re-encodes on already-mosaicked pixels.
  3. Deferred compositing (selected) — keep an ordered `list[AppliedMosaic]` (`mask` + `block_size`); display = `composite(original, applied_mosaics)`; flatten only at save.
- **Selected Approach**: Mosaics are stored as a non-destructive stack. The original image and its embedding are immutable for the session. Applying a mosaic appends to the stack and re-composites for display; undo pops; reset clears; save flattens once via the same `composite` code path.
- **Rationale**: Eliminates all per-apply re-encoding (exactly one encode per session), gives free per-region undo (7.1) as a list pop, and unifies display and save rendering through one deterministic function (5.6 confinement holds by construction).
- **Trade-offs**: Re-compositing is O(stack size) per apply/undo — negligible for the expected handful of regions; can be made incremental by caching the prior composite. Per-region post-hoc editing (e.g., changing one earlier mosaic's block size) is out of scope — only stack-order undo is supported.
- **Follow-up**: Optionally cache the last composite for incremental redraw if stacks grow large.

### Decision: Single-process layered architecture with a UI/inference threading seam
- **Context**: Req 9.1 forbids freezing the UI during inference.
- **Selected Approach**: Domain services run on a worker thread; results delivered back to the UI thread via Qt signals. A request-versioning token discards superseded predictions (Req 9.3).
- **Rationale**: Standard Qt concurrency model; keeps the domain core Qt-agnostic and unit-testable.
- **Trade-offs**: Requires careful ownership of the image buffer across threads (pass immutable snapshots).
- **Follow-up**: Validate that numpy arrays are passed as copies/read-only across the thread boundary.

## Risks & Mitigations
- **Encoder latency on CPU (seconds)** — Mitigate with async compute, a busy indicator (Req 2.2), and embedding caching; allow optional GPU execution provider.
- **Model weights availability** — Tool depends on external ONNX weights; mitigate with explicit load-error handling (Req 2.4) and a configurable model path.
- **Coordinate-space mismatch** (image pixels ↔ 1024-resized ↔ view/zoom) — Centralize all transforms in one coordinate utility to avoid drift; cover with unit tests.
- **Stale embedding after mosaic apply** — Resolved by deferred compositing: the original image is immutable, so the embedding is computed once and never goes stale.
- **Superseded inference results racing the UI** — Use monotonically increasing request tokens; ignore late results.

## References
- [facebookresearch/segment-anything](https://github.com/facebookresearch/segment-anything/blob/main/README.md?plain=1) — SAM architecture, ONNX export notes.
- [Kornia SAM docs](https://kornia.readthedocs.io/en/latest/models/segment_anything.html) — encoder/decoder structure, ViT-B variant.
- [X-AnyLabeling efficientvit_sam.py](https://github.com/CVHub520/X-AnyLabeling/blob/main/anylabeling/services/auto_labeling/efficientvit_sam.py) — PyQt6 + onnxruntime SAM encoder/decoder reference implementation.
- [X-AnyLabeling issue #1127](https://github.com/CVHub520/X-AnyLabeling/issues/1127) — embedding caching for faster interaction.
- [On Efficient Variants of Segment Anything Model: A Survey](https://arxiv.org/pdf/2410.04960) — model component breakdown and efficiency trade-offs.
