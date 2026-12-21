# Data and provenance

This release contains no raw experimental datasets. `dataset_provenance.csv` records the selected public inputs, study/record identifiers, source URLs, byte sizes, publisher MD5 values where recorded, local SHA-256 values and limitations. `checksums.sha256` supports local verification of the external source records referenced by the manifest, not verification of raw files included here (none are included).

Retrieve data from the publication or repository links recorded in `dataset_provenance.csv` and check applicable license and version conditions. Raw files are intentionally not committed. The compact edition uses saved summaries. Raw-data adapters and acquisition workflows belong to the full analysis archive.

The five Yang CSVs contain spatial coordinates and continuous reporter signal; selected files do not provide supplied binary transcription calls. Sabaté selected trajectories are spatial-only. Tünnermann selected records support transcriptional trajectory analysis. Alexander source files and original repository materials are not redistributed here.

License status is not represented as verified where the source record has not been authoritatively resolved. In particular, the Sabaté final Zenodo record license/checksum caveat and Alexander redistribution terms remain open. Public access alone does not grant redistribution rights.

**Alexander supplementary file 7:** the 4,629-byte `elife-41769-supp7-v1.csv` is a valid numeric CSV with 50 rows and eight columns containing published Figure 6E summary values. Its local SHA-256 is `c4dfb3b9c706bb1fdfedc5e10157b79a9185bce081469ed8f3d4588d29f61c60`. In the full archive, `scripts/paired_spatial_analysis.py` reads it at line 101 into `6e_published_reference.csv` as the published-summary comparator. It is not frame-level raw experimental data and was not used to construct the independently reconstructed event profile. The stored output has 50×8 matching columns and values. It is not redistributed here; retrieve it from the registered publisher record subject to applicable terms.
