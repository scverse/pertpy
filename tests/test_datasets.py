from anndata import AnnData

from pertpy.data import _datasets


def test_tian_2019_ipsc_download_url(monkeypatch, tmp_path):
    """tian_2019_ipsc downloads tian_2019_iPSC.h5ad rather than the 404 tian_2019_iPad.h5ad URL."""
    captured = {}

    def fake_download(*, url, output_file_name, output_path, **kwargs):
        captured["url"] = url
        captured["output_file_name"] = output_file_name

    sentinel = AnnData()
    monkeypatch.setattr(_datasets.settings, "datasetdir", tmp_path)
    monkeypatch.setattr(_datasets, "_download", fake_download)
    monkeypatch.setattr(_datasets.sc.io, "read_h5ad", lambda _path: sentinel)

    result = _datasets.tian_2019_ipsc()

    assert result is sentinel
    assert captured["output_file_name"] == "tian_2019_iPSC.h5ad"
    assert captured["url"] == "https://exampledata.scverse.org/pertpy/tian_2019_iPSC.h5ad"
