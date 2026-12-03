# --- START OF FILE globals.py ---

import os
from typing import List, Dict, Any

ROOT_DIR = os.path.dirname(os.path.abspath(__file__))
WORKFLOW_DIR = os.path.join(ROOT_DIR, "workflow")

# Canonical media extensions, defined once so the file dialogs and
# has_image_extension never drift. GIF is intentionally excluded: OpenCV's
# cv2.imread/imwrite (the only image I/O this app uses) cannot decode or
# encode GIF on 4.10 or 4.11, so offering it would silently fail. WEBP works
# via the libwebp bundled with opencv-python.
IMAGE_EXTENSIONS = (".png", ".jpg", ".jpeg", ".bmp", ".webp")
VIDEO_EXTENSIONS = (".mp4", ".mkv")

# Face Mapping Data
source_target_map: List[Dict[str, Any]] = [] # Stores detailed map for image/video processing
simple_map: Dict[str, Any] = {}             # Stores simplified map (embeddings/faces) for live/simple mode

# Paths
source_path: str | None = None
target_path: str | None = None
output_path: str | None = None

# Processing Options
frame_processors: List[str] = []
keep_fps: bool = True
keep_audio: bool = True
keep_frames: bool = False
many_faces: bool = False         # Process all detected faces with default source
map_faces: bool = False          # Use source_target_map or simple_map for specific swaps
poisson_blend: bool = False      # Enable Poisson Blending for smoother face swaps
color_correction: bool = False   # Enable color correction (implementation specific)
nsfw_filter: bool = False

# Video Output Options
video_encoder: str | None = None
video_quality: int | None = None # Typically a CRF value or bitrate

# Live Mode Options
live_mirror: bool = False
live_resizable: bool = True
camera_input_combobox: Any | None = None # Placeholder for UI element if needed
webcam_preview_running: bool = False
show_fps: bool = False
live_async_swap: bool = False    # Run the swap model off the live loop (see AsyncLiveSwapper)
max_fps: int = 0                 # Live output cap; 0 = unlimited (camera speed)
virtual_cam: bool = False        # Publish the processed preview to OBS Virtual Camera
obs_stream: bool = False         # Serve the preview over loopback MJPEG for OBS Browser Source

# Which device runs face detection (the swapper uses execution_providers).
#   "auto" -> same as the selected GPU backend
#   "gpu"  -> force detection onto the GPU (CUDA/DirectML), regardless of backend
#   "cpu"  -> force detection onto the CPU while the swapper stays on the GPU
# Splitting the two lets the CPU detect faces while the GPU swaps (or vice versa).
detection_device: str = "auto"

# Face-paste quality. smart_mask fits the blend to the actual 106-point face
# contour (falls back to the fixed ellipse when landmarks are unavailable);
# color_match nudges the swapped skin toward the target's tone to hide seams.
smart_mask: bool = True
color_match: bool = True
color_match_strength: float = 0.6

# System Configuration
max_memory: int | None = None        # Memory limit in GB? (Needs clarification)
execution_providers: List[str] = []  # e.g., ['DmlExecutionProvider']
execution_threads: int | None = None # Number of threads for CPU execution
gpu_backend: str = "auto"            # UI/CLI alias: auto, directml, cuda, tensorrt, cpu
saved_gpu_backend: str | None = None # Persisted UI choice, applied only when CLI is 'auto'
headless: bool | None = None         # Run without UI?
log_level: str = "error"             # Logging level (e.g., 'debug', 'info', 'warning', 'error')

# Face Processor UI Toggles (Example)
fp_ui: Dict[str, bool] = {"face_enhancer": False, "face_enhancer_gpen256": False, "face_enhancer_gpen512": False}

# Face Swapper Specific Options
face_swapper_enabled: bool = True # General toggle for the swapper processor
opacity: float = 1.0              # Blend factor for the swapped face (0.0-1.0)
sharpness: float = 0.0            # Sharpness enhancement for swapped face (0.0-1.0+)

# Mouth Mask Options
mouth_mask: bool = False           # Enable mouth area masking/pasting
show_mouth_mask_box: bool = False  # Visualize the mouth mask area (for debugging)
mask_feather_ratio: int = 12       # Denominator for feathering calculation (higher = smaller feather)
mask_down_size: float = 0.1        # Expansion factor for lower lip mask (relative)
mask_size: float = 1.0             # Expansion factor for upper lip mask (relative)
mouth_mask_size: float = 0.0       # Mouth mask size (0-100; 0=off, 100=mouth to chin)

# --- START: Added for Frame Interpolation ---
enable_interpolation: bool = True # Toggle temporal smoothing
interpolation_weight: float = 0  # Blend weight for current frame (0.0-1.0). Lower=smoother.
# --- END: Added for Frame Interpolation ---

# Face detection resolution (160, 320, or 640).
# Lower = faster detection, fewer FLOPs, less accurate at distance.
# Changes require face analyser re-init (handled in UI by clearing FACE_ANALYSER).
# DEFAULT_DET_SIZE is the single source of truth for the default — UI,
# face_analyser, and CLI all reference it so they can't drift apart.
DEFAULT_DET_SIZE: int = 640
det_size: int = DEFAULT_DET_SIZE

# Webcam capture resolution requested via cv2.CAP_PROP_FRAME_WIDTH/HEIGHT.
# Camera may negotiate to its nearest supported size — actual size is
# printed in console as "[VideoCapturer] WxH @ FPS".
# Default 640x480: native on virtually every webcam, fastest reliable mode
# on USB 2.0. Higher 16:9 tiers (540/720/1080) selectable in UI.
capture_resolution: tuple = (640, 480)

# --- END OF FILE globals.py ---

import threading
# Re-entrant: every DirectML inference path shares this one lock (DirectML
# forbids concurrent Run calls on a session), and nested helpers may take it.
dml_lock = threading.RLock()

# DirectML adapter index (see IDXGIFactory::EnumAdapters). 0 is the primary GPU.
dml_device_id: int = 0
