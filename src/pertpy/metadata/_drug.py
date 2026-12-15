from __future__ import annotations

import json
from collections import ChainMap
from pathlib import Path
from typing import TYPE_CHECKING, Literal, overload

import pandas as pd
from scanpy import settings

from pertpy._types import require_frame
from pertpy.data._dataloader import _download

from ._look_up import LookUp
from ._metadata import MetaData

if TYPE_CHECKING:
    from collections.abc import Mapping

    from anndata import AnnData


@overload
def _download_drug_annotation(source: Literal["chembl"] = "chembl") -> dict[str, dict[str, list[str]]]: ...
@overload
def _download_drug_annotation(source: Literal["dgidb", "pharmgkb"]) -> pd.DataFrame: ...
def _download_drug_annotation(
    source: Literal["chembl", "dgidb", "pharmgkb"] = "chembl",
) -> pd.DataFrame | dict[str, dict[str, list[str]]]:
    if source == "chembl":
        # Prepared in https://github.com/theislab/pertpy-datasets/blob/main/chembl_data.ipynb
        chembl_path = MetaData._download_metadata("chembl.json")
        with chembl_path.open() as file:
            return json.load(file)

    elif source == "dgidb":
        dgidb_path = MetaData._download_metadata("dgidb.tsv")
        return pd.read_table(dgidb_path)

    else:
        pharmgkb_path = Path(settings.cachedir) / "pharmgkb.tsv"
        if not Path(pharmgkb_path).exists():
            _download(
                url="https://exampledata.scverse.org/pertpy/pharmgkb.zip",
                output_file_name="pharmgkb.zip",
                output_path=settings.cachedir,
                block_size=4096,
                is_zip=True,
            )
            Path.rename(Path(settings.cachedir) / "relationships.tsv", pharmgkb_path)

        pharmgkb_df = pd.read_table(pharmgkb_path)
        pharmgkb_df = pharmgkb_df[pharmgkb_df["Association"] != "not associated"]
        pharmgkb_df = pharmgkb_df[
            (pharmgkb_df["Entity1_type"] == "Gene")
            & ((pharmgkb_df["Entity2_type"] == "Chemical") | (pharmgkb_df["Entity2_type"] == "Disease"))
        ]
        pharmgkb_df = pharmgkb_df.rename(
            columns={
                "Entity2_name": "Compound|Disease",
                "Entity1_name": "Gene",
                "Entity2_type": "Type",
            },
        )
        pharmgkb_df = pharmgkb_df.drop(columns=["Entity1_type", "Entity1_id", "Entity2_id"])

        return pharmgkb_df


class Drug(MetaData):
    """Utilities to fetch metadata for drug studies."""

    def __init__(self):
        self.chembl = self.DrugDataBase(database="chembl")
        self.dgidb = self.DrugDataBase(database="dgidb")
        self.pharmgkb = self.DrugDataBase(database="pharmgkb")

    def annotate(
        self,
        adata: AnnData,
        source: Literal["chembl", "dgidb", "pharmgkb"] = "chembl",
        copy: bool = False,
    ) -> AnnData:
        """Annotates genes by their involvement in applied drugs.

        Genes need to be in HGNC format.

        Args:
            adata: AnnData object containing log-normalised data.
            source: Source of the metadata, chembl, dgidb or pharmgkb.
            copy: Determines whether a copy of the `adata` is returned.

        Returns:
            An AnnData object with a new column `drug` in the var slot.
        """
        if copy:
            adata = adata.copy()

        db = getattr(self, source)
        if not db.loaded:
            db.set()
        interaction = db.data if source == "pharmgkb" else db.dataframe

        if source != "pharmgkb":
            exploded_df = interaction.explode("targets")
            gene_compound_dict = (
                exploded_df.groupby("targets")["compounds"]
                .apply(lambda compounds: "|".join(sorted(set(compounds))))
                .to_dict()
            )

            adata.var["compounds"] = adata.var_names.map(lambda gene: gene_compound_dict.get(gene, ""))
        else:
            compounds = interaction[interaction["Type"] == "Chemical"]
            exploded_df = compounds.explode("Gene")
            gene_compound_dict = (
                exploded_df.groupby("Gene")["Compound|Disease"]
                .apply(lambda compounds: "|".join(sorted(set(compounds))))
                .to_dict()
            )

            adata.var["compounds"] = adata.var_names.map(lambda gene: gene_compound_dict.get(gene, ""))
            diseases = interaction[interaction["Type"] == "Disease"]
            exploded_df = diseases.explode("Gene")
            gene_disease_dict = (
                exploded_df.groupby("Gene")["Compound|Disease"]
                .apply(lambda diseases: "|".join(sorted(set(diseases))))
                .to_dict()
            )

            adata.var["diseases"] = adata.var_names.map(lambda gene: gene_disease_dict.get(gene, ""))
        return adata

    def lookup(self) -> LookUp:
        """Generate LookUp object for Drug.

        The LookUp object provides an overview of the metadata to annotate.
        annotate function has a corresponding lookup function in the LookUp object,
        where users can search the compound and targets in the metadata.

        Returns:
            Returns a LookUp object specific for drug annotation.
        """
        for db in (self.chembl, self.dgidb, self.pharmgkb):
            if not db.loaded:
                db.set()

        return LookUp(
            type="drug",
            transfer_metadata=[
                self.chembl.dataframe,
                require_frame(self.dgidb.data),
                require_frame(self.pharmgkb.data),
            ],
        )

    class DrugDataBase:
        data: pd.DataFrame | Mapping[str, Mapping[str, list[str]]]
        dataframe: pd.DataFrame
        dictionary: Mapping[str, list[str]] | Mapping[str, Mapping[str, list[str]]]

        def __init__(self, database: Literal["chembl", "dgidb", "pharmgkb"] = "chembl"):
            self.database = database
            self.loaded = False

        def set(self) -> None:
            self.loaded = True
            if self.database == "chembl":
                self.data = data = _download_drug_annotation(source="chembl")
                if not isinstance(data, dict):
                    raise ValueError(
                        "The chembl data is in a wrong format. Please clear the cache and reinitialize the object."
                    )
                self.dictionary = data
                targets = dict(ChainMap(*[data[cat] for cat in data]))
                self.dataframe = pd.DataFrame([{"Compound": k, "Targets": v} for k, v in targets.items()])
                self.dataframe = self.dataframe.rename(
                    columns={"Targets": "targets", "Compound": "compounds"},
                )
            elif self.database == "dgidb":
                self.data = data = _download_drug_annotation(source="dgidb")
                if not isinstance(data, pd.DataFrame):
                    raise ValueError(
                        "The dgidb data is in a wrong format. Please clear the cache and reinitialize the object."
                    )
                self.dataframe = data.groupby("drug_claim_name")["gene_claim_name"].apply(list).reset_index()
                self.dataframe = self.dataframe.rename(
                    columns={
                        "gene_claim_name": "targets",
                        "drug_claim_name": "compounds",
                    },
                )
                self.dictionary = dict(zip(self.dataframe["compounds"], self.dataframe["targets"], strict=True))
            else:
                self.data = data = _download_drug_annotation(source="pharmgkb")
                if not isinstance(data, pd.DataFrame):
                    raise ValueError(
                        "The pharmGKB data is in a wrong format. Please clear the cache and reinitialize the object."
                    )
                self.dataframe = data.groupby("Compound|Disease")["Gene"].apply(list).reset_index()
                self.dataframe = self.dataframe.rename(
                    columns={
                        "Gene": "targets",
                        "Compound|Disease": "compounds|diseases",
                    },
                )
                self.dictionary = dict(
                    zip(self.dataframe["compounds|diseases"], self.dataframe["targets"], strict=True)
                )

        def df(self) -> pd.DataFrame:
            if not self.loaded:
                self.set()
            return self.dataframe

        def dict(self) -> Mapping[str, list[str]] | Mapping[str, Mapping[str, list[str]]]:
            if not self.loaded:
                self.set()
            return self.dictionary
