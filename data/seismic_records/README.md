# Earthquake records

The recorded ground motions behind every simulation of the thesis. The models train on synthetic
three-minute runs made from the four training records; the records as recorded serve for validation,
for the test and for further scoring.

- `raw/` holds the files as downloaded, one folder per earthquake.
- `processed/` holds one `.npz` file per record, made by `scripts/convert_records.py`: the two horizontal
  components `H1`, `H2` and the vertical component `V` as acceleration in m/s² on a common time step of
  5 ms (linear interpolation, true amplitude), with the metadata of the record. `records_manifest.csv`
  lists them. The package reads these files through `vsgnn.records`.

The raw files were downloaded from the archive of the Center for Engineering Strong-Motion Data (CESMD,
https://www.strongmotioncenter.org; Haddadi et al., 2008). Their headers name the original source.

| Record (file tag) | Earthquake | Date | M | Station | Source and format | Role in the thesis |
|---|---|---|---|---|---|---|
| `elcentro` | Imperial Valley | 1940-05-18 | 6.9 | El Centro, station 117 | Caltech EERL, Volume II (corrected accelerogram) | training |
| `kerncounty` | Kern County | 1952-07-21 | 7.3 | Taft Lincoln School | Caltech EERL, Volume II | training |
| `landers` | Landers | 1992-06-28 | 7.3 | Joshua Tree | CSMIP/CDMG, `.V2` | training |
| `hectormine` | Hector Mine | 1999-10-16 | 7.1 | Joshua Tree Fire Station | CSMIP/CDMG, `.V2` | training |
| `lomaprieta` | Loma Prieta | 1989-10-17 | 6.9 | Corralitos | CSMIP/CDMG, `.V2` | validation |
| `sanfernando` | San Fernando | 1971-02-09 | 6.6 | Pacoima Dam | Caltech EERL, Volume II | test |

The first horizontal component drives the horizontal ground motion of the model and the vertical
component its vertical one; `H2` is stored but not used. In the simulations every record is scaled to a
fixed horizontal peak acceleration (`vsgnn.records`).

Notes:

- `raw/imperialvalley79_ce01260p/` is the Imperial Valley earthquake of 1979 at the El Centro Imperial
  County Services Building (CSMIP/CDMG). It was downloaded as a candidate for a second test record. The
  file is a 13-channel array of the building, not a free-field record; it was not converted, simulated
  or scored (`scripts/convert_records.py` leaves it out).
- The Tohoku record of 2011, which the baseline configuration still lists as a test record, was never
  loaded, simulated or scored in the thesis. Its files are not part of this repository, and the
  matching entry of `scripts/convert_records.py` is skipped with a line `[FAIL] tohoku`.
- Landers and Hector Mine were recorded at the same station (Joshua Tree Fire Station, CSMIP 22170).
- Running `scripts/convert_records.py` again reproduces the processed arrays to rounding
  (differences below 2e-15 m/s² with numpy 2.5.2).

The records belong to their providers. Please cite CESMD and the original networks when you use them.

Reference: Haddadi, H., Shakal, A., Stephens, C., Savage, W., Huang, M., & Leith, W. (2008). Center for
Engineering Strong-Motion Data (CESMD). Proceedings of the 14th World Conference on Earthquake
Engineering, Beijing, China.
