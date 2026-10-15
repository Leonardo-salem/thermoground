import json
import re

MIN_PIXELS = 65536
MAX_PIXELS = 1_000_000
# A few annotations are run-on generated text (up to ~9,400 characters; median 80, p99 ~200);
# one of them in a training batch ran a 48 GB GPU out of memory. The referring part comes first.
MAX_EXPR_CHARS = 600

RGB = 'Locate the object described by: "{expr}". Reply with only the bounding box as JSON.'
RGBT = (
    "Image 1 is an RGB image and image 2 is a thermal infrared image of the same scene. "
    'Locate the object described by: "{expr}". The bounding box refers to image 1. '
    "Reply with only the bounding box as JSON."
)


TRGB = (
    "Image 1 is a thermal infrared image and image 2 is an RGB image of the same scene. "
    'Locate the object described by: "{expr}". The bounding box refers to image 2. '
    "Reply with only the bounding box as JSON."
)


# The JSON answer is 28 tokens (digits are single tokens); four plain numbers are 17.
PLAIN = "Reply with only the four box coordinates x1 y1 x2 y2."

# --answer bins: one token per coordinate, as OpenVLA does for actions. Values 0..1000 map to the last 1,001
# ordinary vocabulary ids (rare CJK words; the special tokens start at 248044); their embedding rows are trained.
BIN0 = 247043
N_BINS = 1001


def messages(expr, n_images, tir_first=False, answer="json"):
    template = RGB if n_images == 1 else TRGB if tir_first else RGBT
    text = template.format(expr=expr[:MAX_EXPR_CHARS])
    if answer in ("plain", "bins"):
        text = text.replace("Reply with only the bounding box as JSON.", PLAIN)
    return [{"role": "user", "content": [{"type": "image"}] * n_images + [{"type": "text", "text": text}]}]


# Qwen3.5 and Qwen3-VL give boxes in 0..1000 of the image width and height (checked on val, see
# docs/notebook.md), so the processor's resize to multiples of 32 does not enter the mapping.
def answer_text(box, w, h, answer="json"):
    b = to_model(box, w, h)
    return " ".join(map(str, b)) if answer == "plain" else json.dumps({"bbox_2d": b})


def answer_ids(box, w, h):
    return [BIN0 + min(max(v, 0), N_BINS - 1) for v in to_model(box, w, h)]


def box_from_ids(ids):
    """The box from the first four generated ids if they are all coordinate tokens, else None."""
    ids = list(ids[:4])
    if len(ids) < 4 or not all(BIN0 <= i < BIN0 + N_BINS for i in ids):
        return None
    return [float(i - BIN0) for i in ids]


def to_model(box, w, h):
    return [round(box[0] * 1000 / w), round(box[1] * 1000 / h), round(box[2] * 1000 / w), round(box[3] * 1000 / h)]


def from_model(box, w, h):
    x1, y1, x2, y2 = box[0] * w / 1000, box[1] * h / 1000, box[2] * w / 1000, box[3] * h / 1000
    return [min(max(x1, 0), w), min(max(y1, 0), h), min(max(x2, 0), w), min(max(y2, 0), h)]


_NUM = r"-?\d+(?:\.\d+)?"
_BOX = re.compile(rf"\[\s*({_NUM})\s*,\s*({_NUM})\s*,\s*({_NUM})\s*,\s*({_NUM})\s*\]")
_PLAIN = re.compile(rf"\s*({_NUM})\s+({_NUM})\s+({_NUM})\s+({_NUM})\s*")


def parse_box(text):
    """First [x1, y1, x2, y2] after "bbox_2d", else the first four-number list, else an answer of exactly four
    numbers; None if there is none."""
    i = text.find("bbox_2d")
    m = _BOX.search(text, max(i, 0)) or _PLAIN.fullmatch(text)
    return [float(v) for v in m.groups()] if m else None
