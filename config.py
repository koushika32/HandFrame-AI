"""
All tunable thresholds and defaults live here. Nothing else in the codebase
should hardcode a magic number that a user might reasonably want to tweak --
if you find yourself doing that, move the constant here instead.
"""

# ---- Hand tracking (vision/hands.py) ---------------------------------------
MAX_NUM_HANDS = 2
MIN_DETECTION_CONFIDENCE = 0.40  # Lower threshold allows edge-of-frame & partial hand detection
MIN_TRACKING_CONFIDENCE = 0.40   # Keeps tracking hands smoothly during fast rotation
MIN_QUAD_AREA = 1000.0          # Minimum pixel area for valid quads

# ---- Snap gesture (gestures/snap.py) --------------------------------------
# Distances normalized by palm scale (wrist-to-middle-MCP distance)
SNAP_CONTACT_THRESH = 0.40      # palm-scale thumb-middle distance = "touching"
SNAP_VELOCITY_THRESH = 1.4      # palm-scale units/sec separation to count as snap
SNAP_RELEASE_WINDOW = 0.35      # seconds allowed between contact and fast release
SNAP_COOLDOWN = 0.35            # seconds before same hand can fire another snap

# ---- L-Frame gesture (gestures/l_frame.py) --------------------------------
L_FRAME_MIN_ANGLE = 30.0        # min degrees between thumb and index vectors (tolerant to 3D rotation)
L_FRAME_MAX_ANGLE = 155.0       # max degrees between thumb and index vectors (tolerant to 3D rotation)
L_FRAME_CURL_RATIO = 0.75       # max tip-to-MCP/PIP/wrist distance ratio relative to palm scale
L_FRAME_GRACE_FRAMES = 6        # frames to hold tracking across momentary rotation drops (~200ms)
QUAD_EMA_ALPHA = 0.65           # light EMA smoothing for live quad corners

# ---- Filter Cycle gesture (gestures/cycle.py) -----------------------------
CYCLE_APPROACH_THRESH = 0.55    # palm-scale distance between fingertips for heart/O gesture
CYCLE_SEPARATE_THRESH = 1.10    # palm-scale distance to re-arm cycle trigger
CYCLE_COOLDOWN = 0.4            # seconds cooldown between successive filter cycles

# ---- Pull + release gesture (gestures/pull_release.py) ---------------------
PINCH_ENTER = 0.25              # palm-scale distance for pinch start
PINCH_EXIT = 0.38               # palm-scale distance for pinch release (hysteresis)

# ---- Freeze gesture (gestures/tap.py) -------------------------------------
TAP_CONTACT_THRESH = 0.25       # palm-scale thumb-index distance = "tap contact"
TAP_MAX_CONTACT_SEC = 0.25      # max contact duration (seconds) to count as quick tap (not held pinch)
TAP_SYNC_WINDOW_SEC = 0.20      # max delta-t between left and right hand taps to count as synchronized
TAP_COOLDOWN_SEC = 0.60         # seconds cooldown before next freeze toggle can fire
FREEZE_ARBITRATION_SEC = 0.25   # seconds to suppress snap & pinch-release after freeze toggle
FREEZE_FRAME_RECENT_SEC = 0.40  # max seconds after live frame ends that a tap can still freeze it

# ---- Video defaults (video/source.py) --------------------------------------
DEFAULT_WIDTH = 640
DEFAULT_HEIGHT = 480
DEFAULT_FPS = 30

# ---- Effects & Transitions (effects/transitions.py) ------------------------
DEFAULT_PENDING_FILTER = "sepia"     # shown inside the keyframe at startup
DEFAULT_ACTIVE_FILTER = "none"       # applied to the whole frame at startup
TRANSITION_DURATION_SEC = 0.20       # seconds for quad collapse/fade transition (200ms)

# ---- Keys (app.py) -----------------------------------------------------------
QUIT_KEYS = (ord("q"), ord("Q"), 27)             # 'q', 'Q', and ESC
CYCLE_FILTER_KEYS = (ord("n"), ord("N"))         # 'n'/'N' to cycle pending filter
ACTIVE_FILTER_KEYS = (ord("a"), ord("A"))        # 'a'/'A' to cycle full-screen active filter
UNFREEZE_KEYS = (ord("f"), ord("F"), ord("c"), ord("C"))  # 'f'/'c' to unfreeze/clear frozen frame
TOGGLE_HUD_KEYS = (ord("h"), ord("H"))           # 'h'/'H' to toggle debug HUD
CYCLE_FILTER_KEY = ord("n")                      # backwards-compatible alias
TOGGLE_HUD_KEY = ord("h")                        # backwards-compatible alias
