# Ideogram 4 NF4 model configuration
MODEL_ID = "ideogram-4-nf4"
MODEL_REPO = "ideogram-ai/ideogram-4-nf4"
PRECISION = "bf16"
GPU_TYPE = "H100"

# Modal infrastructure. These names create a distinct deployed endpoint and state.
MODAL_APP_NAME = "ideogram-4-nf4-inference"
MODEL_CACHE_VOLUME = "ideogram-4-nf4-hf-cache"
JOBS_DICT_NAME = "ideogram-4-nf4-jobs"

# Ideogram 4 supports multiples of 16 from 256 through 2048, up to 6:1.
DEFAULT_WIDTH = 1024
DEFAULT_HEIGHT = 1024
MIN_DIMENSION = 256
MAX_DIMENSION = 2048
DIMENSION_MULTIPLE = 16

DEFAULT_SAMPLER_PRESET = "V4_DEFAULT_20"
DEFAULT_STEPS = 20
DEFAULT_CFG = 7.0
SAMPLER_PRESETS = {
    "V4_QUALITY_48": {
        "num_steps": 48,
        "guidance_schedule": (3.0,) * 3 + (7.0,) * 45,
        "mu": 0.0,
        "std": 1.5,
    },
    "V4_DEFAULT_20": {
        "num_steps": 20,
        "guidance_schedule": (3.0,) * 2 + (7.0,) * 18,
        "mu": 0.0,
        "std": 1.75,
    },
    "V4_TURBO_12": {
        "num_steps": 12,
        "guidance_schedule": (3.0,) * 1 + (7.0,) * 11,
        "mu": 0.5,
        "std": 1.75,
    },
}

# Compatibility with clients that still submit Lens-style aspect ratios.
DEFAULT_ASPECT_RATIO = "1:1"
SUPPORTED_ASPECT_RATIOS = ("1:2", "9:16", "2:3", "3:4", "1:1", "4:3", "3:2", "16:9", "2:1")

# Quality gate behavior
RAISE_ON_QUALITY_GATE_FAILURE = False
