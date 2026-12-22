import os
import tempfile

# Keep test runs from reading or writing the user's baseline cache.
os.environ.setdefault("SEARCHRL_CACHE_DIR", tempfile.mkdtemp(prefix="searchrl-test-cache-"))
