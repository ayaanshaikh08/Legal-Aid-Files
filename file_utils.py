import hashlib
from pathlib import Path
from typing import Generator, List, Optional


def find_files(
    root_dir: str,
    extensions: Optional[List[str]] = None,
    recursive: bool = True,
) -> Generator[Path, None, None]:
    root = Path(root_dir)
    if not root.exists():
        return

    pattern = "**/*" if recursive else "*"
    for path in root.glob(pattern):
        if not path.is_file():
            continue
        if extensions is not None:
            if path.suffix.lower() not in extensions:
                continue
        yield path


def create_directory(dir_path: str) -> Path:
    path = Path(dir_path)
    path.mkdir(parents=True, exist_ok=True)
    return path


def calculate_file_hash(file_path: str, algorithm: str = "sha256") -> str:
    hasher = hashlib.new(algorithm)
    with open(file_path, "rb") as f:
        while True:
            chunk = f.read(65536)
            if not chunk:
                break
            hasher.update(chunk)
    return hasher.hexdigest()


def file_size_mb(file_path: str) -> float:
    path = Path(file_path)
    if not path.exists():
        return 0.0
    return path.stat().st_size / (1024 * 1024)


def is_pdf(file_path: str) -> bool:
    return Path(file_path).suffix.lower() == ".pdf"


def is_dta(file_path: str) -> bool:
    return Path(file_path).suffix.lower() == ".dta"
