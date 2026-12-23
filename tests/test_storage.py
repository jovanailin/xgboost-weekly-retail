import numpy as np
import pytest
import xgboost as xgb

from retailxgb import storage


@pytest.fixture
def local_models(tmp_path, monkeypatch):
    """Models go to a temporary folder, whatever is configured on this machine."""
    monkeypatch.delenv("RETAILXGB_HF_REPO", raising=False)
    monkeypatch.setattr(storage, "ROOT", tmp_path)
    monkeypatch.setattr(storage, "MODELS", tmp_path / "models")
    return tmp_path / "models"


def small_model():
    rng = np.random.default_rng(0)
    x = rng.normal(size=(200, 3))
    y = rng.poisson(np.exp(0.5 * x[:, 0])) + 1
    return xgb.train({"objective": "count:poisson", "seed": 0}, xgb.DMatrix(x, y), 5), x


def test_models_are_stored_under_a_tag_and_read_back(local_models):
    model, x = small_model()
    storage.save_models({"regression": (model, {"trees": 5})}, "v1")
    assert sorted(f.name for f in (local_models / "v1").iterdir()) == ["regression.json", "regression.ubj"]
    copy, meta = storage.load_model("regression", "v1")
    assert meta == {"trees": 5}
    assert np.allclose(copy.predict(xgb.DMatrix(x)), model.predict(xgb.DMatrix(x)))


def test_a_tag_is_never_overwritten(local_models):
    model, _ = small_model()
    storage.save_models({"regression": (model, {})}, "v1")
    with pytest.raises(FileExistsError):
        storage.save_models({"regression": (model, {})}, "v1")


def test_the_model_repository_comes_from_the_environment_or_a_local_file(local_models, monkeypatch):
    assert storage.hf_repo() is None
    (local_models.parent / ".hf_repo").write_text("someone/models\n", encoding="utf-8")
    assert storage.hf_repo() == "someone/models"
    monkeypatch.setenv("RETAILXGB_HF_REPO", "someone/other")
    assert storage.hf_repo() == "someone/other"
