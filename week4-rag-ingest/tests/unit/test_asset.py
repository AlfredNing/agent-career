import pytest
from pydantic import ValidationError

from rag_ingest.models import Asset


def test_asset_is_normalized() -> None:
    asset = Asset(
        asset_id=" img-001 ",
        type="image",
        path="assets/pdf/img_001.png",
        page=2,
    )

    assert asset.asset_id == "img-001"
    assert asset.path == "assets/pdf/img_001.png"


@pytest.mark.parametrize(
    "bad_path",
    [
        "../secret.png",
        "/tmp/a.png",
        "images/a.png",
        "assets/../a.png",
        r"assets\img.png",
    ],
)
def test_asset_rejects_unsafe_path(bad_path: str) -> None:
    with pytest.raises(ValidationError):
        Asset(
            asset_id="bad",
            type="image",
            path=bad_path,
        )


def test_asset_page_must_be_positive() -> None:
    with pytest.raises(ValidationError):
        Asset(
            asset_id="bad-page",
            type="image",
            path="assets/a.png",
            page=0,
        )