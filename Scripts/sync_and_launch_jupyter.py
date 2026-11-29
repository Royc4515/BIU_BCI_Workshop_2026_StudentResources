"""Download/sync the BCI Workshop 2026 GitHub repository into
~/BCI_Workshop_2026/Materials (or C:\\BCI_Workshop_2026\\Materials)
and launch JupyterLab directly inside that folder.
"""

from __future__ import annotations

import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import urllib.request
import zipfile

REPO_URL = "https://github.com/urikorisky/BIU_BCI_Workshop_2026_StudentResources.git"
REPO_ZIP_URL = (
    "https://github.com/urikorisky/BIU_BCI_Workshop_2026_StudentResources/archive/refs/heads/main.zip"
)


def workshop_root() -> Path:
    if sys.platform.startswith("win"):
        return Path(r"C:\BCI_Workshop_2026")
    return Path.home() / "BCI_Workshop_2026"


def sync_materials(materials_dir: Path) -> None:
    materials_dir.parent.mkdir(parents=True, exist_ok=True)
    has_git = shutil.which("git") is not None

    if (materials_dir / ".git").is_dir() and has_git:
        print(f"Updating existing git repo in {materials_dir}...")
        subprocess.run(
            ["git", "-C", str(materials_dir), "stash", "push", "-u", "-m", "auto-preserve"],
            check=False,
        )
        subprocess.run(["git", "-C", str(materials_dir), "pull", "--rebase"], check=False)
        subprocess.run(["git", "-C", str(materials_dir), "stash", "pop"], check=False)
        return

    if has_git and not materials_dir.exists():
        print(f"Cloning {REPO_URL} into {materials_dir}...")
        res = subprocess.run(["git", "clone", REPO_URL, str(materials_dir)], check=False)
        if res.returncode == 0:
            return

    print(f"Downloading course files ZIP from GitHub into {materials_dir}...")
    with tempfile.TemporaryDirectory(prefix="bci_materials_") as tmp:
        zip_path = Path(tmp) / "repo.zip"
        urllib.request.urlretrieve(REPO_ZIP_URL, zip_path)
        with zipfile.ZipFile(zip_path) as zf:
            zf.extractall(tmp)
        extracted_roots = [
            p for p in Path(tmp).iterdir() if p.is_dir() and p.name.startswith("BIU_BCI_Workshop")
        ]
        if not extracted_roots:
            raise RuntimeError("Could not find extracted repository folder in ZIP")
        src = extracted_roots[0]
        materials_dir.mkdir(parents=True, exist_ok=True)
        shutil.copytree(src, materials_dir, dirs_exist_ok=True)


def main() -> int:
    root = workshop_root()
    materials_dir = root / "Materials"
    try:
        sync_materials(materials_dir)
    except Exception as exc:
        print(f"Warning: could not sync from GitHub ({exc}). Opening local folder instead.")

    target_dir = materials_dir if materials_dir.is_dir() else root
    venv_py = (
        root / ".venv" / "Scripts" / "python.exe"
        if sys.platform.startswith("win")
        else root / ".venv" / "bin" / "python"
    )
    py_exe = str(venv_py) if venv_py.is_file() else sys.executable

    print(f"Launching JupyterLab in {target_dir}...")
    os.execv(py_exe, [py_exe, "-m", "jupyterlab", f"--notebook-dir={target_dir}"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
