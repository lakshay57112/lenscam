"""Deploy LensCam's web app to a free static Hugging Face Space, from Windows, macOS or Linux.

Object detection, face detection and the emotion CNN all run in the visitor's browser, so the
page works as a static site. With no server there, the Lens answers from the on-device detector
(marked "static demo"). The full CrewAI Lens needs the FastAPI server: run it locally, or use
the Dockerfile on a container host. (Hugging Face Docker Spaces need a PRO plan.)

Uploads through the Hugging Face API, so the emotion model's weights go up without Git LFS.

Setup once:
    pip install -U huggingface_hub
    hf auth login            # paste an access token with "Write" permission

Deploy (creates the Space the first time, updates it after that):
    python scripts/deploy_hf.py <hf-username> [space-name]

Check what would be uploaded without uploading:
    python scripts/deploy_hf.py <hf-username> --dry-run
"""

from __future__ import annotations

import argparse
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
WEB = ROOT / "web"
SPACE_README = ROOT / "deploy" / "hf_space_README.md"


def files_to_upload() -> list[tuple[str, Path]]:
    """(path in the Space, local file): the web app at the Space's root, plus its README."""
    out = [(path.relative_to(WEB).as_posix(), path) for path in sorted(WEB.rglob("*"))
           if path.is_file() and path.name != ".gitkeep"]
    out.append(("README.md", SPACE_README))
    return out


def git_version() -> str:
    try:
        return subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=ROOT,
                              capture_output=True, text=True, check=True).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return "local"


def main() -> None:
    parser = argparse.ArgumentParser(description="Deploy LensCam to a Hugging Face Space.")
    parser.add_argument("username", help="your Hugging Face username")
    parser.add_argument("space", nargs="?", default="lenscam", help="Space name (default: lenscam)")
    parser.add_argument("--dry-run", action="store_true", help="list the files, upload nothing")
    args = parser.parse_args()

    repo_id = f"{args.username}/{args.space}"
    files = files_to_upload()
    total_mb = sum(p.stat().st_size for _, p in files) / 1e6
    print(f"{len(files)} files, {total_mb:.1f} MB -> {repo_id}")

    if args.dry_run:
        for remote, _ in files:
            print("  " + remote)
        return

    from huggingface_hub import CommitOperationAdd, HfApi

    api = HfApi()
    api.create_repo(repo_id, repo_type="space", space_sdk="static", exist_ok=True)

    ops = [CommitOperationAdd(path_in_repo=remote, path_or_fileobj=str(local)) for remote, local in files]
    api.create_commit(repo_id=repo_id, repo_type="space", operations=ops,
                      commit_message=f"Deploy LensCam from {git_version()}")
    print(f"Uploaded. Live in a minute: https://huggingface.co/spaces/{repo_id}")


if __name__ == "__main__":
    main()
