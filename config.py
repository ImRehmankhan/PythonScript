"""Default settings. Change values here or override them with command-line flags."""

# Depth Anything V2 metric models (output is in meters).
# "indoor" is trained for rooms (max ~20 m), "outdoor" for open scenes (max ~80 m).
DEPTH_MODELS = {
    ("indoor", "small"): "depth-anything/Depth-Anything-V2-Metric-Indoor-Small-hf",
    ("indoor", "base"): "depth-anything/Depth-Anything-V2-Metric-Indoor-Base-hf",
    ("indoor", "large"): "depth-anything/Depth-Anything-V2-Metric-Indoor-Large-hf",
    ("outdoor", "small"): "depth-anything/Depth-Anything-V2-Metric-Outdoor-Small-hf",
    ("outdoor", "base"): "depth-anything/Depth-Anything-V2-Metric-Outdoor-Base-hf",
    ("outdoor", "large"): "depth-anything/Depth-Anything-V2-Metric-Outdoor-Large-hf",
}

DEFAULT_SCENE = "indoor"        # indoor or outdoor
DEFAULT_SIZE = "small"          # small (fast on CPU), base, large

# YOLO weights. "yolov8n.pt" detects people and common objects.
# Replace with your own PPE / construction-machine model, e.g. "models/ppe.pt".
DEFAULT_YOLO_MODEL = "yolov8n.pt"
DEFAULT_CONF = 0.35             # minimum detection confidence

# Horizontal field of view of the camera in degrees.
# Phone main camera is about 65-75. Wide-angle is 100+. Change it if you know the real value.
DEFAULT_HFOV_DEG = 70.0

# A person closer than this (meters) to a non-person object triggers a warning.
DEFAULT_WARN_DISTANCE_M = 1.0

# Open-vocabulary detector used by the API (finds objects by text name).
OPEN_VOCAB_MODEL = "yolov8s-worldv2.pt"
OPEN_VOCAB_CONF = 0.15          # lower = finds more objects but more false detections

# If nobody is detected (for example a close-up of only hands and legs), the API tries these
# names to find a partly visible worker. They are reported as a worker with partly_visible=true.
PERSON_FALLBACK_NAMES = ["worker", "person's legs", "hands wearing work gloves"]
PERSON_FALLBACK_CONF = 0.25

# Searched in every photo when Next.js sends no "targets". One name per thing; keep names short.
DEFAULT_TARGETS = [
    # power tools and machines
    "cutting machine", "angle grinder", "grinding disc", "circular saw", "power drill", "jackhammer",
    "nail gun", "hammer", "welding machine", "concrete mixer", "concrete vibrator",
    "bar bending machine", "generator", "air compressor",
    # vehicles and heavy equipment
    "excavator", "bulldozer", "loader", "road roller", "forklift", "telehandler", "crane",
    "crane hook", "truck", "concrete pump", "scissor lift", "boom lift", "car", "trailer",
    # lifting
    "lifting apparatus", "hoist chain", "lifting rope", "suspended load",
    # work at height and access
    "ladder", "scaffolding", "scaffold platform", "open edge", "floor opening", "handrail",
    "guardrail", "staircase",
    # structure and formwork
    "formwork", "steel beam", "steel column", "concrete column",
    # excavation
    "excavation pit", "trench", "pile of soil", "manhole",
    # materials
    "rebar", "stacked pipes", "pile of bricks", "cement bags", "wooden planks", "pallet",
    "metal sheets", "concrete block", "barrel", "bucket", "wheelbarrow",
    # utilities and hazards
    "gas cylinder", "electrical panel", "electric cable", "hose", "fuel tank",
    "chemical container", "fire extinguisher",
    # barriers and signs
    "safety barrier", "fence", "traffic cone", "warning sign", "caution tape",
    # rail work
    "railway track", "railway sleepers", "rail section",
]