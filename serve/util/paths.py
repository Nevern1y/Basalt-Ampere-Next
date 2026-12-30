"""Native filesystem paths for deeply nested engine and distribution trees."""
import os
from pathlib import Path


def filesystem_path(directory: Path, *, subtree: bool = False) -> Path:
    """Use extended paths before creating a Windows directory or an arbitrarily deep subtree."""
    if os.name != 'nt':
        return directory
    path = os.path.abspath(directory)
    # Directory creation can fail at MAX_PATH - 12, before the file name is appended.
    if path.startswith(('\\\\?\\', '\\\\.\\')) or (not subtree and len(path.encode('utf-16-le')) < 2 * (260 - 12)):
        return directory
    return Path('\\\\?\\UNC\\' + path[2:] if path.startswith('\\\\') else '\\\\?\\' + path)
