# Implementation Plan

- [x] 1. Foundation: project setup, configuration, and shared types
- [x] 1.1 Scaffold the project, dependencies, and test infrastructure
  - Create the Python package layout (UI, application, domain layers) and configure dependencies: PySide6, onnxruntime, numpy, opencv-python.
  - Set up the test toolchain (pytest, pytest-qt) so the suite runs with zero collected failures on an empty project.
  - Add a configuration module holding the SAM encoder/decoder model paths, the mosaic block-size valid range, supported image formats, and overlay/marker colors.
  - Observable: `pytest` runs green and the configured defaults (block-size range, model paths, colors) are importable.
  - _Requirements: 6.1_

- [x] 1.2 Define shared domain types and typed errors
  - Define the immutable value objects used across layers: a labeled prompt point (positive/negative), a mask result (boolean mask, low-res mask, IoU score), and an applied-mosaic record (mask plus clamped block size).
  - Define typed error classes for model-load failure, image-decode failure, and image-save failure.
  - Observable: types and errors import cleanly and the prompt-label values map to positive and negative as defined in the design.
  - _Requirements: 2.4, 1.4, 8.3_

- [x] 2. Core domain services
- [x] 2.1 (P) Implement coordinate mapping and prompt bounds validation
  - Convert image-pixel prompt points into the SAM 1024-long-side resized/padded coordinate frame, producing the point-coordinate and point-label arrays for the decoder.
  - Provide a bounds check that reports whether a click lies within the image, so out-of-bounds clicks can be rejected.
  - Centralize the resize/normalize/pad parameters here as the single source of truth for image↔model transforms.
  - Observable: unit tests confirm correct scaling for non-square images and that positive/negative labels and in-bounds/out-of-bounds cases resolve correctly.
  - _Requirements: 3.1, 3.5, 4.1, 4.2_
  - _Boundary: CoordinateMapper_

- [x] 2.2 (P) Implement mosaic pixelation and non-destructive compositing
  - Pixelate a masked region by downscaling its bounding box and upscaling with nearest-neighbor, selecting the result only where the mask is true so pixels outside the mask are unchanged.
  - Clamp any requested block size to the valid range before use.
  - Composite an ordered list of applied mosaics over the original image, applying each in order, so the same deterministic function produces both the on-screen display and the flattened save output.
  - Observable: unit tests confirm out-of-mask pixels are bit-identical, block-size clamping holds at both bounds, an empty mask returns the input unchanged, and compositing an empty list returns a copy of the original.
  - _Requirements: 5.1, 5.2, 5.4, 5.6, 6.1, 6.2, 6.3, 7.1, 8.1_
  - _Boundary: MosaicProcessor_

- [x] 2.3 (P) Implement image loading and saving
  - Decode supported formats (PNG, JPEG, BMP, WEBP) into an RGB image, raising the typed decode error on unsupported or corrupt input.
  - Write a provided image (the flattened composite) to a chosen path in the format inferred from the extension, raising the typed save error on failure.
  - Observable: loading a valid file returns an RGB array, loading a corrupt file raises the decode error, and a save round-trip produces a file that re-decodes successfully.
  - _Requirements: 1.1, 1.4, 8.1, 8.3_
  - _Boundary: ImageService_

- [x] 2.4 Implement SAM segmentation (encode-once, decode-per-click)
  - Load the encoder and decoder ONNX sessions, surfacing the typed model-load error when weights are missing or invalid.
  - Compute the image embedding for the original image as the single expensive operation per loaded image.
  - Decode a mask from the cached embedding plus the accumulated labeled points, selecting the highest-quality mask and feeding the previous low-res mask back to stabilize refinement, without recomputing the embedding.
  - Observable: with a stubbed ONNX session, unit tests confirm the decoder feed has correct shapes/labels, the highest-IoU mask is selected, and refinement reuses the embedding (encode is not called again).
  - _Requirements: 2.1, 2.3, 2.4, 3.1, 3.2, 4.1, 4.2, 9.2_
  - _Boundary: SegmentationService_
  - _Depends: 2.1_

- [x] 3. Application layer: threading and session orchestration
- [x] 3.1 Implement the background inference worker
  - Run encode and decode requests off the UI thread, each tagged with a monotonic request token, reporting completion or failure through signals.
  - Keep the worker stateless beyond the injected segmentation service and never touch UI objects.
  - Observable: a simulated multi-second encode does not block the calling thread, and results are delivered tagged with their originating token.
  - _Requirements: 2.1, 2.2, 9.1, 9.3_
  - _Boundary: InferenceWorker_
  - _Depends: 2.4_

- [x] 3.2 Implement the session controller and deferred-compositing state machine
  - Own all session state (immutable original, cached embedding, prompt points, current mask, ordered applied-mosaics list, dirty/ready flags, request token) and emit state-change signals to the UI.
  - Orchestrate the flows: on load trigger one encode and gate interaction until ready; on click add the point and request a decode; discard superseded results by token; on confirm append a mosaic, re-composite for display, clear points, set dirty, and trigger no re-encode.
  - Handle clear selection, undo last point, undo last mosaic (gated when none applied), reset (clear all mosaics), and save (flatten then delegate to image saving), and disable segmentation/refinement/apply when no image is loaded or while busy; ignore confirm when no mask exists.
  - Observable: controller unit tests confirm token supersession drops stale results, applying multiple mosaics triggers exactly one encode, undo/reset adjust the mosaic stack and dirty flag, and gating disables actions with no image or while busy.
  - _Requirements: 1.5, 2.2, 2.4, 4.5, 4.6, 5.3, 5.5, 6.2, 7.1, 7.2, 7.3, 8.2, 8.3, 9.2, 9.3_
  - _Boundary: SessionController_
  - _Depends: 2.2, 2.3, 2.4, 3.1_

- [x] 4. UI layer
- [x] 4.1 (P) Build the interactive image canvas
  - Render the composited display image, draw the predicted mask as a pink contour overlay, and draw prompt markers (green for positive, a distinct color for negative) at clicked locations.
  - Capture left-click as a positive prompt and right-click as a negative prompt, emit them in image coordinates, ignore clicks outside the image, and support zoom/pan that affect only the view while preserving the image aspect ratio.
  - Observable: clicking inside the image produces a marker and emits a labeled point, out-of-bounds clicks emit nothing, and zooming/panning leaves the underlying image data unchanged.
  - _Requirements: 1.2, 1.3, 3.2, 3.3, 3.4, 4.3, 4.4, 3.5_
  - _Boundary: ImageCanvas_

- [x] 4.2 (P) Build the controls panel
  - Provide a block-size control bound to the valid range and emit changes, and display a status/busy indicator reflecting model loading, ready, and inference-in-progress states.
  - Observable: changing the block-size control emits the new value, and the indicator visibly switches between busy and ready states.
  - _Requirements: 2.2, 2.3, 3.4, 6.1, 6.2_
  - _Boundary: ControlsPanel_

- [x] 4.3 (P) Build the main window shell
  - Provide the menu/toolbar, file open/save dialogs, and key bindings (confirm-apply, undo, clear, reset, save), and reflect unsaved changes in the window title.
  - Observable: the open and save dialogs launch, the key bindings emit their corresponding intents, and the title shows a modified indicator when changes are unsaved.
  - _Requirements: 1.1, 7.3, 8.1, 8.2_
  - _Boundary: MainWindow_

- [x] 5. Integration and application wiring
- [x] 5.1 Wire the UI to the session controller and assemble the entry point
  - Connect canvas, controls, and main-window intents to the controller and route controller signals back to update the displayed image, overlay, markers, status indicator, dirty title, and action-enabled states.
  - Assemble the application entry point that constructs the window, controller, worker, and services and launches the app.
  - Observable: launching the app loads an image, shows a busy indicator during encode, enables interaction when ready, renders mask overlays on click, and applies a mosaic on confirm — end to end.
  - _Requirements: 1.1, 1.2, 1.5, 2.2, 2.3, 3.2, 3.3, 4.3, 5.1, 5.3, 8.2_
  - _Depends: 3.2, 4.1, 4.2, 4.3_

- [x] 6. Validation
- [x] 6.1 (P) Add integration tests for the core flows
  - Cover load → encode → ready transition with a stub encoder, the click → predict → overlay → confirm → composite-and-no-re-encode flow, and a save round-trip producing a re-decodable flattened image.
  - Observable: integration tests pass and assert exactly one encode occurs across a multi-mosaic session.
  - _Requirements: 2.1, 2.2, 2.3, 3.1, 5.1, 5.2, 8.1, 9.2_
  - _Depends: 5.1_

- [x] 6.2 (P) Add UI end-to-end tests
  - Drive the UI to confirm left-click yields a green marker and contour overlay, right-click adds a distinct marker and shrinks the mask, confirm applies a mosaic and clears the overlay, undo reverts the last mosaic, and actions are disabled before an image is loaded and while busy.
  - Observable: pytest-qt tests pass for marker rendering, refinement, apply, undo, and gating behaviors.
  - _Requirements: 1.5, 2.2, 3.3, 4.2, 4.4, 4.6, 5.1, 5.3, 7.1_
  - _Depends: 5.1_

- [x]* 6.3 (P) Add performance regression tests
  - Verify the UI thread is not blocked during a simulated multi-second encode and that refinement clicks and mosaic applications invoke only the decoder or pure compositing, keeping the encode count constant after load.
  - Observable: tests assert the encode count stays at one across refinements and mosaic applications, and the UI thread remains responsive during encode.
  - _Requirements: 9.1, 9.2_
  - _Depends: 5.1_
