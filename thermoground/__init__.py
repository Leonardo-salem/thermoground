import os

# Model weights go to the data volume, not ~/.cache. Must run before huggingface_hub is imported.
os.environ.setdefault("HF_HOME", os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data", "hf"))
