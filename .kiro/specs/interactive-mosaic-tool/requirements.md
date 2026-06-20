# Requirements Document

## Introduction
The Interactive Mosaic Tool is a desktop GUI application for applying mosaic (pixelation) effects to selected regions of an image. Instead of manually drawing selection boundaries, the user clicks a point on the image and an interactive segmentation model (Segment Anything, ViT-B class) automatically generates a contour-following mask of the underlying object. The user refines the mask with additional positive/negative clicks and confirms with the spacebar to apply the mosaic. The interaction model and visual feedback are inspired by X-AnyLabeling: positive points are shown as green markers and the predicted mask is drawn as a colored contour overlay.

## Boundary Context
- **In scope**: Loading and displaying a single image; click-based interactive segmentation; positive/negative point refinement; mask preview overlay; mosaic application to the confirmed mask region; adjustable mosaic strength; clearing/resetting the current selection; saving the mosaicked result.
- **Out of scope**: Batch processing of multiple images, video, training or fine-tuning the segmentation model, polygon/rectangle manual annotation tools, blur/effects other than mosaic, cloud processing, and dataset/label export formats.
- **Adjacent expectations**: A pre-trained Segment Anything (ViT-B) style model and its encoder/decoder weights are available locally for inference; the tool consumes this model rather than producing it.

## Requirements

### Requirement 1: Image Loading and Display
**Objective:** As a user, I want to load and view an image in the application, so that I can select regions to mosaic.

#### Acceptance Criteria
1. When the user selects an image file in a supported format (PNG, JPEG, BMP, WEBP), the Mosaic Tool shall load the image and display it in the main canvas.
2. While an image is displayed, the Mosaic Tool shall fit the image within the canvas viewport while preserving its aspect ratio.
3. When the user zooms or pans the canvas, the Mosaic Tool shall update the displayed view while keeping the underlying image pixel data unchanged.
4. If the selected file cannot be decoded as a supported image, then the Mosaic Tool shall display an error message and retain the previously loaded image, if any.
5. While no image is loaded, the Mosaic Tool shall disable segmentation, refinement, and mosaic-application actions.

### Requirement 2: Model Initialization and Status
**Objective:** As a user, I want the segmentation model to be ready before I interact, so that clicks reliably produce masks.

#### Acceptance Criteria
1. When an image is loaded, the Mosaic Tool shall compute the image embedding required for interactive segmentation.
2. While the model is loading or computing the image embedding, the Mosaic Tool shall display a busy/progress indicator and prevent segmentation clicks from being processed.
3. When the image embedding computation completes, the Mosaic Tool shall display a ready status and enable segmentation interaction.
4. If the segmentation model or its weights cannot be loaded, then the Mosaic Tool shall display an error message describing the failure and shall disable segmentation actions.

### Requirement 3: Point-Based Segmentation
**Objective:** As a user, I want to click a point on an object, so that the tool automatically creates a mask following the object's contour.

#### Acceptance Criteria
1. When the user left-clicks a point on the image and the model is ready, the Mosaic Tool shall treat the click as a positive prompt and generate a predicted mask for the object at that location.
2. When a predicted mask is generated, the Mosaic Tool shall render the mask as a colored contour overlay aligned with the image without modifying the underlying pixels.
3. When the user places a positive point, the Mosaic Tool shall display a green marker at the clicked location.
4. While a prediction is in progress, the Mosaic Tool shall provide visual feedback that inference is running.
5. If a click occurs outside the image bounds, then the Mosaic Tool shall ignore the click and shall not generate a mask.

### Requirement 4: Mask Refinement
**Objective:** As a user, I want to add or remove regions from the predicted mask with additional clicks, so that the mask matches the area I intend to mosaic.

#### Acceptance Criteria
1. When the user left-clicks an additional point while a mask exists, the Mosaic Tool shall add that point as a positive prompt and regenerate the mask to include the indicated region.
2. When the user right-clicks a point while a mask exists, the Mosaic Tool shall add that point as a negative prompt and regenerate the mask to exclude the indicated region.
3. When the Mosaic Tool regenerates the mask, the Mosaic Tool shall update the contour overlay to reflect all accumulated positive and negative points.
4. When the user places a negative point, the Mosaic Tool shall display a visually distinct marker (distinct from positive-point markers) at the clicked location.
5. When the user requests to clear the current selection, the Mosaic Tool shall remove all prompt points and the current mask and shall return the canvas to the unmasked view.
6. When the user undoes the most recent point, the Mosaic Tool shall remove that point and regenerate the mask from the remaining points.

### Requirement 5: Mosaic Application
**Objective:** As a user, I want to confirm the mask and apply a mosaic to it, so that the selected region is obscured.

#### Acceptance Criteria
1. When the user presses the spacebar while a confirmed mask exists, the Mosaic Tool shall apply a mosaic (pixelation) effect to the image pixels within the mask region.
2. When the mosaic is applied, the Mosaic Tool shall composite the mosaicked region back into the working image so that subsequent selections operate on the updated image.
3. When the mosaic is applied, the Mosaic Tool shall clear the active prompt points and mask overlay, leaving the tool ready for a new selection.
4. While a mosaic strength (block size) setting is configured, the Mosaic Tool shall apply the mosaic at that block size.
5. If the spacebar is pressed while no mask exists, then the Mosaic Tool shall take no action.
6. The Mosaic Tool shall constrain the mosaic effect to the mask region so that pixels outside the mask remain unchanged.

### Requirement 6: Mosaic Configuration
**Objective:** As a user, I want to adjust the mosaic intensity, so that the obscuring level fits my needs.

#### Acceptance Criteria
1. The Mosaic Tool shall provide a control to set the mosaic block size within a defined valid range.
2. When the user changes the mosaic block size, the Mosaic Tool shall use the new value for subsequent mosaic applications.
3. If the user enters a block-size value outside the valid range, then the Mosaic Tool shall clamp the value to the nearest valid bound.

### Requirement 7: History and Recovery
**Objective:** As a user, I want to undo applied mosaics, so that I can recover from mistakes.

#### Acceptance Criteria
1. When the user requests undo after a mosaic has been applied, the Mosaic Tool shall revert the working image to its state before the most recent mosaic application.
2. While no mosaic operation has been applied since loading, the Mosaic Tool shall disable the mosaic-undo action.
3. When the user requests to reset the image, the Mosaic Tool shall restore the originally loaded image and discard all applied mosaics and active selections.

### Requirement 8: Saving the Result
**Objective:** As a user, I want to save the edited image, so that I can keep the mosaicked output.

#### Acceptance Criteria
1. When the user requests to save and a destination is chosen, the Mosaic Tool shall write the current working image to the selected file in a supported format.
2. While there are unsaved mosaic changes, the Mosaic Tool shall indicate that the working image has been modified since the last save.
3. If the save operation fails, then the Mosaic Tool shall display an error message and shall retain the current working image in memory.

### Requirement 9: Performance and Responsiveness
**Objective:** As a user, I want interaction to remain responsive during inference, so that the tool feels usable.

#### Acceptance Criteria
1. While the model is running inference, the Mosaic Tool shall keep the user interface responsive and shall not freeze the main window.
2. When the user places a refinement point, the Mosaic Tool shall update the predicted mask using the precomputed image embedding without recomputing the full embedding.
3. If a new prediction is requested before a previous prediction completes, then the Mosaic Tool shall use the result of the most recent request and discard superseded results.
