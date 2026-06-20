# Technical Design: Interactive Mosaic Tool

## Overview

**Purpose**: This feature delivers a desktop GUI application that lets a user obscure regions of an image by clicking on objects rather than tracing them by hand. A Segment Anything (ViT-B) model turns a click into a contour-following mask, which the user refines with positive/negative clicks and confirms with the spacebar to apply a mosaic.

**Users**: Individuals who need to anonymize or censor parts of images (faces, hands, logos, text) will use this for a click → refine → mosaic workflow modeled on X-AnyLabeling.

**Impact**: Greenfield application. It introduces a single-process Python desktop app composed of a Qt UI layer, an application/session controller, and a Qt-agnostic domain core (segmentation, mosaic, image I/O) backed by onnxruntime.

### Goals
- Click-driven interactive segmentation using SAM ViT-B with sub-second refinement after the initial image encode.
- Mosaic applied strictly within the confirmed mask region, with adjustable block size.
- Responsive UI that never freezes during model inference, with no re-encode between mosaic applications.
- Undo/reset and save of the composited result.

### Non-Goals
- Batch/folder processing, video, or any non-mosaic effect (blur, fill).
- Training, fine-tuning, or exporting the segmentation model; weights are consumed as pre-built ONNX files.
- Manual annotation primitives (polygon/rectangle drawing) and dataset label export.
- Multi-image projects, layers, or per-mosaic editing after application beyond stack-order undo.

## Boundary Commitments

### This Spec Owns
- The desktop application lifecycle and window/canvas UI.
- Session state: the immutable loaded original image, the ordered list of applied mosaics (`mask` + `block_size`), active prompt points, current predicted mask, dirty flag.
- Orchestration of segmentation inference (encode-once on the original / decode-per-click) and deferred mosaic compositing (composite for display, flatten on save).
- The contract by which the UI requests masks and mosaics from the domain core.

### Out of Boundary
- The SAM model weights themselves and their training/export — consumed as external ONNX files at a configured path.
- The onnxruntime and OpenCV libraries' internal behavior.
- File-system permissions and OS-level file dialogs beyond invoking them.

### Allowed Dependencies
- `onnxruntime` (SAM encoder/decoder inference).
- `numpy` / `opencv-python` (image decode/encode, resize, mosaic, mask ops).
- `PySide6` (GUI, canvas, threading primitives).
- Pre-exported SAM ViT-B `encoder.onnx` and `decoder.onnx` weights at a configurable path.

### Revalidation Triggers
- Change to the SAM ONNX decoder I/O contract (input names/shapes, `point_labels` semantics).
- Change to the session-state ownership/threading model (e.g., introducing shared mutable buffers).
- Change to the mosaic compositing rule (what "inside the mask" means, or stacking order of multiple mosaics).
- Change to the deferred-compositing model (e.g., reverting to eager flatten that would require embedding recompute).

## Architecture

### Architecture Pattern & Boundary Map

Selected pattern: **Layered architecture with a strict UI → Controller → Domain dependency direction** and a single threading seam between the UI thread and an inference worker. The domain core is Qt-agnostic and unit-testable.

```mermaid
graph TB
    subgraph UI_Layer
        MainWindow
        ImageCanvas
        ControlsPanel
    end
    subgraph Application_Layer
        SessionController
        InferenceWorker
    end
    subgraph Domain_Layer
        ImageService
        SegmentationService
        MosaicProcessor
        CoordinateMapper
    end
    subgraph External
        OnnxEncoder[SAM encoder onnx]
        OnnxDecoder[SAM decoder onnx]
        FileSystem
    end

    MainWindow --> ImageCanvas
    MainWindow --> ControlsPanel
    ImageCanvas --> SessionController
    ControlsPanel --> SessionController
    SessionController --> ImageService
    SessionController --> MosaicProcessor
    SessionController --> InferenceWorker
    InferenceWorker --> SegmentationService
    SegmentationService --> CoordinateMapper
    SegmentationService --> OnnxEncoder
    SegmentationService --> OnnxDecoder
    ImageService --> FileSystem
```

**Architecture Integration**:
- **Selected pattern**: Layered/MVC-ish. UI emits intents; `SessionController` owns session state and orchestrates; domain services are pure with respect to Qt.
- **Domain/feature boundaries**: Segmentation, mosaic, image I/O, and coordinate mapping are separate single-responsibility services with no cross-ownership of state.
- **New components rationale**: `SessionController` centralizes mutable state to avoid hidden shared ownership; `InferenceWorker` isolates the threading seam; `CoordinateMapper` centralizes error-prone space transforms.
- **Steering compliance**: No steering docs exist (greenfield); decisions are recorded in `research.md`.

### Dependency Direction (enforced)
`numpy/onnx types → CoordinateMapper → Domain Services (Image/Segmentation/Mosaic) → InferenceWorker → SessionController → UI (Qt views)`. Each layer imports only from layers to its left. UI never imports onnxruntime directly; domain services never import PySide6.

### Technology Stack

| Layer | Choice / Version | Role in Feature | Notes |
|-------|------------------|-----------------|-------|
| GUI / Frontend | PySide6 (Qt 6.x) | Window, `QGraphicsView` canvas, overlays, threading (`QThread`/signals) | LGPL; matches X-AnyLabeling UX |
| Application / Services | Python 3.11+ | Session orchestration, inference worker | Type hints + `numpy.typing` for type safety |
| Model Inference | onnxruntime 1.17+ | Run SAM ViT-B encoder/decoder ONNX | Optional `onnxruntime-gpu` execution provider |
| Image Processing | numpy 1.26+, opencv-python 4.9+ | Decode/encode, resize, mosaic, mask compositing | Pure array ops, model-independent |
| Model Weights | SAM ViT-B `encoder.onnx`, `decoder.onnx` | External pre-exported assets | Configurable path; load-error handled |

## File Structure Plan

### Directory Structure
```
mosaic_tool/
├── app/
│   └── main.py                 # Entry point: builds MainWindow, wires controller
├── ui/
│   ├── main_window.py          # MainWindow: menu/toolbar, key handling (Space, Ctrl+Z, etc.)
│   ├── image_canvas.py         # QGraphicsView canvas: clicks, zoom/pan, mask+marker overlay
│   └── controls_panel.py       # Block-size control, status/busy indicator
├── app_layer/
│   ├── session_controller.py   # Session state + orchestration; emits/consumes Qt signals
│   └── inference_worker.py     # Worker thread: runs encode/decode off the UI thread
├── domain/
│   ├── image_service.py        # Load images, encode/save the flattened composite
│   ├── segmentation_service.py # SAM encoder/decoder wrapper (encode-once on original, decode-per-click)
│   ├── mosaic_processor.py     # Pixelation, per-region apply, and multi-mosaic compositing
│   ├── coordinate_mapper.py    # pixel <-> 1024-resized <-> view-space transforms
│   └── types.py                # Shared dataclasses/enums (PromptPoint, PromptLabel, MaskResult, AppliedMosaic, ...)
└── config.py                   # Model paths, defaults (block size range, colors)
```

### Modified Files
- None (greenfield).

## System Flows

### Image load → embedding ready (async)
```mermaid
sequenceDiagram
    participant User
    participant Canvas as ImageCanvas
    participant Ctrl as SessionController
    participant Worker as InferenceWorker
    participant Seg as SegmentationService

    User->>Ctrl: open image
    Ctrl->>Ctrl: load via ImageService, set original, clear applied_mosaics
    Ctrl->>Canvas: display original, mark busy
    Ctrl->>Worker: request encode token=t
    Worker->>Seg: encode original image
    Seg-->>Worker: embedding
    Worker-->>Ctrl: embedding ready token=t
    Ctrl->>Canvas: clear busy, enable interaction
```

The embedding is computed once from the **original** image and cached for the whole session. Applying mosaics never mutates the original, so the embedding is never invalidated or recomputed.

### Click → predict → refine → apply mosaic
```mermaid
sequenceDiagram
    participant User
    participant Canvas as ImageCanvas
    participant Ctrl as SessionController
    participant Worker as InferenceWorker
    participant Seg as SegmentationService
    participant Mosaic as MosaicProcessor

    User->>Canvas: left click (positive) / right click (negative)
    Canvas->>Ctrl: add point (image-space, label)
    Ctrl->>Worker: request decode token=t with all points
    Worker->>Seg: decode using cached embedding
    Seg-->>Worker: mask + low_res_mask
    Worker-->>Ctrl: mask result token=t
    Ctrl->>Ctrl: discard if token superseded
    Ctrl->>Canvas: draw contour overlay + point markers
    User->>Ctrl: press Space
    Ctrl->>Ctrl: append AppliedMosaic(mask, block_size), set dirty, clear points/mask
    Ctrl->>Mosaic: composite(original, applied_mosaics)
    Mosaic-->>Ctrl: display image
    Ctrl->>Canvas: show composited display image
```

Applying a mosaic only appends to `applied_mosaics` and re-composites for **display**; the original pixels and the cached embedding are untouched, so the next click is immediately interactive with no re-encode. The flattened image is produced once at save time.

## Requirements Traceability

| Requirement | Summary | Components | Interfaces | Flows |
|-------------|---------|------------|------------|-------|
| 1.1–1.5 | Load/display image, fit, zoom/pan, errors, gate actions | ImageService, ImageCanvas, SessionController | `ImageService.load`, canvas render | Load flow |
| 2.1–2.4 | Embedding compute, busy/ready status, load errors | SegmentationService, InferenceWorker, SessionController | `SegmentationService.encode` | Load flow |
| 3.1–3.5 | Left-click positive prompt → contour mask, green marker, bounds check | SegmentationService, CoordinateMapper, ImageCanvas | `SegmentationService.predict` | Click flow |
| 4.1–4.6 | Add/remove points, regenerate, markers, clear, undo point | SessionController, SegmentationService, ImageCanvas | `SessionController` point ops | Click flow |
| 5.1–5.6 | Space appends mosaic, re-composite for display, clear, strength, no-op, confine | MosaicProcessor, SessionController | `MosaicProcessor.apply` / `composite` | Apply flow |
| 6.1–6.3 | Block-size control with clamping | ControlsPanel, MosaicProcessor, SessionController | block-size state | — |
| 7.1–7.3 | Undo last applied mosaic (pop list), gate undo, reset to original | SessionController, MosaicProcessor | `applied_mosaics` stack | Apply flow |
| 8.1–8.3 | Save flattened composite, dirty indicator, save errors | ImageService, MosaicProcessor, SessionController, MainWindow | `MosaicProcessor.composite`, `ImageService.save` | — |
| 9.1–9.3 | Responsive UI, reuse embedding, discard superseded results | InferenceWorker, SessionController, SegmentationService | request tokens | Both flows |

## Components and Interfaces

| Component | Domain/Layer | Intent | Req Coverage | Key Dependencies (P0/P1) | Contracts |
|-----------|--------------|--------|--------------|--------------------------|-----------|
| ImageService | Domain | Decode loaded images, encode/save the flattened composite | 1, 8 | numpy, opencv (P0) | Service |
| SegmentationService | Domain | SAM encode-once on original / decode-per-click | 2, 3, 9 | onnxruntime (P0), CoordinateMapper (P0) | Service |
| CoordinateMapper | Domain | Transforms between pixel / 1024-resized / view spaces | 3, 4 | numpy (P0) | Service |
| MosaicProcessor | Domain | Pixelate a region and composite a stack of mosaics over the original | 5, 6, 7, 8 | numpy, opencv (P0) | Service |
| InferenceWorker | Application | Run encode/decode off the UI thread, deliver via signals | 2, 9 | SegmentationService (P0), Qt threads (P0) | Service, Event |
| SessionController | Application | Own session state, orchestrate services, enforce gating | 1–9 | all domain services (P0), InferenceWorker (P0) | State, Event |
| MainWindow | UI | Menus/toolbar, key bindings, file dialogs, dirty title | 1, 7, 8 | SessionController (P0) | State |
| ImageCanvas | UI | Render image+overlay, capture clicks/zoom/pan | 1, 3, 4 | SessionController (P0) | State |
| ControlsPanel | UI | Block-size control, status indicator | 2, 6 | SessionController (P1) | State |

### Domain Layer

#### SegmentationService

| Field | Detail |
|-------|--------|
| Intent | Wrap SAM ViT-B ONNX: compute image embedding once, decode masks per prompt set |
| Requirements | 2.1, 2.3, 2.4, 3.1, 3.2, 9.2 |

**Responsibilities & Constraints**
- Load encoder/decoder ONNX sessions; surface a typed load error if weights are missing/invalid.
- Compute and return the image embedding for the **original** image; this is the only expensive operation and runs once per loaded image.
- Decode a mask from the cached embedding plus a list of labeled points, reusing the prior low-res mask for refinement stability.
- Owns no session/UI state; pure function of inputs + loaded model. Because segmentation always runs against the original embedding, applying mosaics does not affect it.

**Dependencies**
- Outbound: CoordinateMapper — transform points to the 1024-resized frame (P0).
- External: onnxruntime — encoder/decoder inference (P0); SAM ViT-B ONNX weights (P0).

**Contracts**: Service [x]

##### Service Interface
```python
from dataclasses import dataclass
from enum import IntEnum
import numpy as np
import numpy.typing as npt

ImageRGB = npt.NDArray[np.uint8]        # (H, W, 3)
Embedding = npt.NDArray[np.float32]     # (1, 256, 64, 64)
MaskBool = npt.NDArray[np.bool_]        # (H, W)
LowResMask = npt.NDArray[np.float32]    # (1, 1, 256, 256)

class PromptLabel(IntEnum):
    POSITIVE = 1
    NEGATIVE = 0

@dataclass(frozen=True)
class PromptPoint:
    x: float            # image-pixel coordinates
    y: float
    label: PromptLabel

@dataclass(frozen=True)
class MaskResult:
    mask: MaskBool          # boolean mask at original image resolution
    low_res_mask: LowResMask
    iou: float              # predicted quality score

class SegmentationService:
    def __init__(self, encoder_path: str, decoder_path: str) -> None: ...
    # Raises ModelLoadError if weights cannot be loaded (2.4)
    def encode(self, image: ImageRGB) -> Embedding: ...                  # 2.1
    def predict(
        self,
        embedding: Embedding,
        image_size: tuple[int, int],            # (H, W) original
        points: list[PromptPoint],
        prev_low_res: LowResMask | None = None,
    ) -> MaskResult: ...                                                 # 3.1, 4.1, 4.2, 9.2
```
- **Preconditions**: `encode` requires a valid RGB image (the original); `predict` requires a non-empty `points` list and the embedding produced from the original image.
- **Postconditions**: `predict` returns a boolean mask aligned to original resolution; `prev_low_res` fed as `mask_input` when present.
- **Invariants**: Decoder maps `PromptLabel.POSITIVE→1`, `NEGATIVE→0`, padding `→ -1`; coordinates always transformed via CoordinateMapper before inference.

**Implementation Notes**
- Integration: Builds decoder feed dict `{image_embeddings, point_coords, point_labels, mask_input, has_mask_input, orig_im_size}`; thresholds output logits at 0 for the boolean mask. When multiple masks are returned, select the highest-IoU mask.
- Validation: Reject empty point lists; verify embedding shape `(1,256,64,64)`.
- Risks: Encoder CPU latency (seconds) — always invoked via InferenceWorker, never on the UI thread.

#### MosaicProcessor

| Field | Detail |
|-------|--------|
| Intent | Pixelate a single masked region, and composite an ordered stack of mosaics over the original |
| Requirements | 5.1, 5.2, 5.4, 5.6, 6.1, 6.2, 6.3, 7.1, 8.1 |

**Responsibilities & Constraints**
- Pure transform: given an image, a boolean mask, and a block size, return a new image with the masked region pixelated and everything else identical.
- Composite an ordered list of `AppliedMosaic` over the original image to produce the display/flattened image, applying each in order so later mosaics layer over earlier ones.
- Clamp block size to the configured valid range; never mutate inputs in place.

**Dependencies**
- External: numpy/opencv — downscale/upscale and `np.where` compositing (P0).

**Contracts**: Service [x]

##### Service Interface
```python
@dataclass(frozen=True)
class AppliedMosaic:
    mask: MaskBool          # boolean mask at original image resolution
    block_size: int         # already clamped to the valid range

class MosaicProcessor:
    MIN_BLOCK: int = 4
    MAX_BLOCK: int = 128

    @staticmethod
    def clamp_block(block_size: int) -> int: ...                 # 6.3
    def apply(self, image: ImageRGB, mask: MaskBool, block_size: int) -> ImageRGB: ...  # 5.1, 5.2, 5.6, 6.2
    def composite(self, original: ImageRGB, mosaics: list[AppliedMosaic]) -> ImageRGB: ...  # 5.2, 7.1, 8.1
```
- **Preconditions**: `mask.shape == image.shape[:2]`; `block_size` clamped via `clamp_block`. `composite` requires each mosaic mask to match `original.shape[:2]`.
- **Postconditions**: `apply` returns a new array; pixels where `mask` is False are bit-identical to input (5.6). `composite([])` returns a copy of `original`; `composite` is a pure fold of `apply` over the list, preserving order.
- **Invariants**: Mosaic is computed by downscaling the (bounded) masked region by `1/block` and upscaling with nearest-neighbor, then selecting it only where mask is True.

**Implementation Notes**
- Integration: For efficiency, mosaic the bounding-box crop of the mask, then composite with `np.where(mask[...,None], mosaicked, image)`. `composite` folds `apply` over `mosaics` starting from `original`; deterministic, so the display image and the saved image are produced by the same code path.
- Validation: Empty mask → return input unchanged.
- Risks: None significant; model-independent and deterministic. Re-compositing the full stack on each apply/undo is O(stack size) — negligible for the expected handful of regions; the display can cache the last composite and append only the newest mosaic for incremental redraw if needed.

#### ImageService

| Field | Detail |
|-------|--------|
| Intent | Decode loaded images and encode/write the flattened composite |
| Requirements | 1.1, 1.4, 8.1, 8.3 |

**Responsibilities & Constraints**
- Decode supported formats (PNG/JPEG/BMP/WEBP) into RGB `uint8`; raise a typed error on failure.
- Encode/write a provided image (the flattened composite produced by MosaicProcessor) to a chosen path/format.
- Stateless: holds no image buffers; the original is owned by SessionController. Reset (7.3) is handled by the controller clearing `applied_mosaics`, not by this service.

**Dependencies**
- External: opencv/numpy for decode/encode; file system (P0).

**Contracts**: Service [x]

##### Service Interface
```python
class ImageService:
    def load(self, path: str) -> ImageRGB: ...     # 1.1; raises ImageDecodeError (1.4)
    def save(self, image: ImageRGB, path: str) -> None: ...   # 8.1; raises ImageSaveError (8.3)
    @staticmethod
    def is_supported(path: str) -> bool: ...
```
- **Preconditions/Postconditions**: `load` returns contiguous RGB array; `save` receives the flattened composite from `MosaicProcessor.composite` and writes in the format inferred from the path extension.

#### CoordinateMapper

| Field | Detail |
|-------|--------|
| Intent | Single source of truth for coordinate transforms |
| Requirements | 3.1, 3.5, 4.1, 4.2 |

**Responsibilities & Constraints**
- Convert image-pixel points to the SAM 1024-long-side resized/padded frame for the decoder.
- Validate that a click lies within image bounds (3.5).
- View ↔ image transforms (zoom/pan) are applied in the canvas but the mapping math lives here for testability.

**Contracts**: Service [x]

##### Service Interface
```python
class CoordinateMapper:
    @staticmethod
    def to_model_space(points: list[PromptPoint], image_size: tuple[int, int]) -> tuple[np.ndarray, np.ndarray]:
        # returns (point_coords (1,N,2) f32, point_labels (1,N) f32) in 1024-resized frame
        ...
    @staticmethod
    def in_bounds(x: float, y: float, image_size: tuple[int, int]) -> bool: ...   # 3.5
```

### Application Layer

#### SessionController

| Field | Detail |
|-------|--------|
| Intent | Own all session state and orchestrate domain services + worker; enforce gating |
| Requirements | 1.5, 2.2, 4.5, 4.6, 5.3, 5.5, 7.1, 7.2, 8.2, 9.3 |

**Responsibilities & Constraints**
- Single owner of mutable session state (no hidden shared ownership): the immutable original image, the cached embedding, prompt point list, current `MaskResult`, the ordered `applied_mosaics` list, derived display image, dirty flag, model-ready flag, current request token.
- Translate UI intents (open/click/space/undo/reset/save/block-size) into service calls and emit state-change signals back to the UI.
- Gate actions: disable segmentation/refinement/apply while no image is loaded (1.5) or while busy (2.2); ignore Space when no mask (5.5); discard superseded inference results by token (9.3).

**Dependencies**
- Inbound: MainWindow, ImageCanvas, ControlsPanel — user intents (P0).
- Outbound: ImageService, MosaicProcessor (P0); InferenceWorker — async encode/decode (P0).

**Contracts**: State [x] / Event [x]

##### State Management
- **State model**: `SessionState` dataclass holding `original`, `embedding`, points, mask, `applied_mosaics: list[AppliedMosaic]`, `dirty: bool`, `ready: bool`, `request_token: int`. The display image is derived via `MosaicProcessor.composite(original, applied_mosaics)`.
- **Persistence & consistency**: All mutations occur on the UI thread in response to either UI intents or worker-completion signals; the worker never mutates state directly.
- **Concurrency strategy**: Monotonic `request_token` incremented on each new encode/decode request; results carrying an older token are dropped (9.3). The embedding is computed once on load and never invalidated, so applying/undoing a mosaic never triggers an encode — only a re-composite of the display image.

##### Event Contract
- Subscribed (from UI): `open_requested`, `point_added(x,y,label)`, `clear_requested`, `undo_point_requested`, `apply_mosaic_requested`, `undo_mosaic_requested`, `reset_requested`, `save_requested(path)`, `block_size_changed(n)`.
- Published (to UI): `image_changed`, `mask_changed`, `points_changed`, `status_changed(busy|ready|error,msg)`, `dirty_changed(bool)`, `actions_enabled_changed`.

**Implementation Notes**
- Integration: On `apply_mosaic_requested` with a mask present → append `AppliedMosaic(mask, clamp_block(block_size))` to `applied_mosaics`, set dirty, clear points/mask, recompute the display image via `MosaicProcessor.composite`, and emit `image_changed`. No encode is requested. On `undo_mosaic_requested` → pop the last `AppliedMosaic`, re-composite, update dirty (8.2/7.1); on `reset_requested` → clear `applied_mosaics` and re-composite to the original (7.3). On `save_requested` → flatten via `composite` and hand to `ImageService.save`.
- Validation: Reject point additions while `not ready`; clamp block size via MosaicProcessor; gate undo-mosaic when `applied_mosaics` is empty (7.2).
- Risks: Cross-thread image buffer sharing — pass read-only/copied numpy snapshots to the worker. The original (and its embedding) are immutable for the session, simplifying thread safety.

#### InferenceWorker

| Field | Detail |
|-------|--------|
| Intent | Execute encode/decode on a worker thread and report results via signals |
| Requirements | 2.1, 2.2, 9.1, 9.3 |

**Responsibilities & Constraints**
- Receive encode/decode requests (each tagged with a token) and run them off the UI thread.
- Emit `encode_done(token, embedding)` / `predict_done(token, MaskResult)` / `failed(token, error)`.
- Stateless beyond the injected SegmentationService; never touches UI objects.

**Contracts**: Service [x] / Event [x]
- **Ordering/delivery**: Requests processed FIFO; only the latest token is acted upon by the controller (superseded results ignored at the controller, 9.3).

### UI Layer (summary-only)

- **MainWindow** — Menu/toolbar and key bindings: Space = apply mosaic (5.1), Ctrl+Z = undo (point if mask active else mosaic, 4.6/7.1), Esc/Clear = clear selection (4.5), Ctrl+R = reset (7.3), Ctrl+S = save (8.1). Reflects dirty state in the title (8.2). *Implementation Note*: pure view; delegates all logic to SessionController via signals.
- **ImageCanvas** — `QGraphicsView`/`QGraphicsScene` rendering the composited display image (original + applied mosaics), the mask contour overlay (pink), and point markers (green positive / red negative). Captures left/right clicks → `point_added` with the correct label, and zoom/pan that affect only the view (1.3). Ignores clicks outside image bounds (3.5). *Implementation Note*: holds no authoritative state; redraws from controller signals.
- **ControlsPanel** — Block-size spin/slider bound to `block_size_changed` (6.1–6.2) and a status/busy indicator driven by `status_changed` (2.2, 2.3). *Implementation Note*: presentational.

## Data Models

### Domain Model
- **SessionState** (aggregate root, owned by SessionController): `original: ImageRGB`, `embedding: Embedding | None`, `points: list[PromptPoint]`, `current_mask: MaskResult | None`, `applied_mosaics: list[AppliedMosaic]`, `dirty: bool`, `ready: bool`, `request_token: int`. The display image is a derived value (`composite(original, applied_mosaics)`), not stored authoritatively.
- **Invariants**:
  - `current_mask` is non-None only when `points` is non-empty.
  - `embedding` corresponds to the immutable `original` image; once computed it stays valid for the whole session and is never invalidated by mosaic operations.
  - `applied_mosaics` is the ordered stack of confirmed mosaics; popping the last entry is mosaic undo (7.1); empty ⇒ undo-mosaic disabled (7.2) and clearing it is reset (7.3).
  - `dirty` is True iff `applied_mosaics` has changed since the last save.
  - Value objects (`PromptPoint`, `MaskResult`, `AppliedMosaic`) are immutable (`frozen=True`).

### Data Contracts & Integration
- **SAM decoder feed** (numpy): `image_embeddings (1,256,64,64) f32`, `point_coords (1,N,2) f32`, `point_labels (1,N) f32` (1/0/-1), `mask_input (1,1,256,256) f32`, `has_mask_input (1,) f32`, `orig_im_size (2,) f32`. Produced by SegmentationService via CoordinateMapper.
- No persistent storage, database, or network contracts (single-process desktop app).

## Error Handling

### Error Strategy
Fail fast at boundaries with typed exceptions in the domain core, translated by SessionController into `status_changed(error, message)` signals so the UI shows actionable, non-fatal messages while retaining prior valid state.

### Error Categories and Responses
- **User errors**: Unsupported/corrupt image → `ImageDecodeError` → message + keep previous image (1.4). Click outside bounds → ignored silently (3.5). Space with no mask → no-op (5.5).
- **System errors**: Missing/invalid model weights → `ModelLoadError` → error status + segmentation disabled (2.4). Save failure → `ImageSaveError` → message + session state (original + applied mosaics) retained in memory (8.3).
- **Concurrency**: Superseded inference results dropped by token comparison (9.3); inference exceptions surfaced as `failed(token, error)` and shown as a transient error status.

### Monitoring
Lightweight: structured logging of model load, encode timing, decode timing, and errors to a local log; no external telemetry.

## Testing Strategy

### Unit Tests
- `MosaicProcessor.apply`: pixels outside mask are unchanged (5.6); block-size clamping (6.3); empty mask returns input unchanged.
- `CoordinateMapper.to_model_space`: correct 1024-resize scaling and label mapping (positive→1, negative→0); `in_bounds` edge cases (3.5).
- `SegmentationService.predict`: builds correct decoder feed shapes; selects highest-IoU mask; feeds `prev_low_res` as `mask_input` (9.2) — with a mocked onnxruntime session.
- `SessionController`: token supersession drops stale results (9.3); apply-mosaic appends to `applied_mosaics`, clears points, and does NOT trigger an encode (5.3, 9.2); undo gating when `applied_mosaics` is empty (7.2).

### Integration Tests
- Load image → async encode → ready status transition (2.1–2.3) with a stub encoder.
- Click → predict → mask emitted → Space → `applied_mosaics` appended, display re-composited, and NO re-encode triggered (full apply flow, 9.2).
- Save round-trip: flattened composite written and re-decodable in a supported format (8.1).

### E2E / UI Tests (pytest-qt)
- Left-click produces a green marker and a contour overlay; right-click adds a red marker and shrinks the mask (3.3, 4.2, 4.4).
- Spacebar applies mosaic and clears the overlay (5.1, 5.3); Ctrl+Z reverts the last mosaic (7.1).
- Actions are disabled before an image is loaded and while busy (1.5, 2.2).

### Performance
- Verify the UI thread is not blocked during a simulated multi-second encode (9.1).
- Verify refinement clicks invoke only the decoder (encode call count stays constant across refinements) (9.2).
- Verify that applying multiple mosaics in one session triggers exactly one encode (on load), confirming no per-apply re-encode (9.2).

## Performance & Scalability
- **Targets**: Encode runs exactly once per loaded image; post-encode refinement and mosaic apply are decoder-only or pure NumPy and feel interactive. Encoder runs async with a busy indicator; never on the UI thread.
- **Techniques**: Compute the original's embedding once and keep it for the session (no re-encode after mosaics); reuse low-res mask across refinement; mosaic only the mask bounding box; recompute the display composite incrementally (cache prior composite, layer the newest mosaic) when the stack grows; offer optional `onnxruntime-gpu` execution provider.

## Security Considerations
- All processing is local; no network egress. The only external inputs are user-selected image files and configured model-weight paths — validated/typed at load. No auth, no sensitive-data transmission.
