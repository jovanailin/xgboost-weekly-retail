"""Where the trained models are kept. They are never committed to git.

Without any setup, models are written to the git-ignored folder models/<tag>/.

To keep them in a private Hugging Face repository instead, put its id (user/name) in the
environment variable RETAILXGB_HF_REPO, or in a one-line file `.hf_repo` in the root of this
repository (git-ignored). The files then only pass through a temporary folder, and no copy
stays on disk.
"""
from __future__ import annotations

import json
import os
import tempfile
from pathlib import Path

import xgboost as xgb

ROOT = Path(__file__).resolve().parents[2]
MODELS = ROOT / "models"


def hf_repo():
    """Id of the Hugging Face repository for the models, or None to use models/."""
    repo = os.environ.get("RETAILXGB_HF_REPO", "").strip()
    file = ROOT / ".hf_repo"
    if not repo and file.exists():
        repo = file.read_text(encoding="utf-8").strip()
    return repo or None


def _write(models, folder):
    for name, (model, meta) in models.items():
        model.save_model(str(folder / f"{name}.ubj"))
        (folder / f"{name}.json").write_text(json.dumps(meta, indent=2, default=str), encoding="utf-8")


def save_models(models, tag):
    """Store the models under a new tag. `models` maps a name to (booster, metadata).
    An existing tag is never overwritten, so a tag always names one version of the models."""
    repo = hf_repo()
    if repo is None:
        folder = MODELS / tag
        if folder.exists():
            raise FileExistsError(f"{folder} exists; choose a new tag")
        folder.mkdir(parents=True)
        _write(models, folder)
        return
    from huggingface_hub import HfApi
    api = HfApi()
    if not api.model_info(repo).private:
        raise RuntimeError("the model repository must be private")
    if tag in [t.name for t in api.list_repo_refs(repo).tags]:
        raise FileExistsError(f"the tag {tag} exists in the model repository; choose a new tag")
    with tempfile.TemporaryDirectory() as tmp:
        _write(models, Path(tmp))
        api.upload_folder(repo_id=repo, folder_path=tmp, commit_message=f"Models {tag}")
    api.create_tag(repo, tag=tag)


def load_model(name, tag):
    """The model `name` stored under `tag`: (booster, metadata)."""
    model = xgb.Booster()
    repo = hf_repo()
    if repo is None:
        folder = MODELS / tag
        model.load_model(str(folder / f"{name}.ubj"))
        return model, json.loads((folder / f"{name}.json").read_text(encoding="utf-8"))
    from huggingface_hub import hf_hub_download
    with tempfile.TemporaryDirectory() as tmp:
        model.load_model(hf_hub_download(repo, f"{name}.ubj", revision=tag, local_dir=tmp))
        meta = json.loads(Path(hf_hub_download(repo, f"{name}.json", revision=tag,
                                               local_dir=tmp)).read_text(encoding="utf-8"))
    return model, meta
