"""Fetch and verify registered checkpoints before a backend opens them."""

import hashlib
import os
import shutil
from dataclasses import dataclass
from pathlib import Path
from tempfile import NamedTemporaryFile
from urllib.request import urlopen


@dataclass(frozen=True)
class Checkpoint:
    filename: str
    url: str
    sha256: str

    def cached_path(self) -> Path:
        """Return the verified local file, downloading it if necessary."""
        configured_cache = os.environ.get('UPSCALE_TOOLS_MODEL_CACHE')
        cache = Path(configured_cache).expanduser() if configured_cache else Path.home() / '.cache' / 'upscale-tools'
        destination = cache / self.filename
        if destination.is_file() and self._matches(destination):
            return destination

        cache.mkdir(parents=True, exist_ok=True)
        with NamedTemporaryFile(dir=cache, suffix='.download', delete=False) as file:
            pending = Path(file.name)
        try:
            with urlopen(self.url, timeout=60) as source, pending.open('wb') as target:
                shutil.copyfileobj(source, target)
            if not self._matches(pending):
                raise RuntimeError(f'Checkpoint hash mismatch: {self.filename}')
            pending.replace(destination)
        finally:
            pending.unlink(missing_ok=True)
        return destination

    def _matches(self, path: Path) -> bool:
        with path.open('rb') as file:
            return hashlib.file_digest(file, 'sha256').hexdigest() == self.sha256
