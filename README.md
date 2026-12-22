# MIPP-DH

MIPP-DH picks P and S arrivals and predicts E, N and Z first-motion signs at each P arrival in downhole microseismic arrays. This release runs the MIPP-DH field experiment in *MIPP-DH: A Cross-Receiver Deep Learning Model for Integrated Phase Picking and Three-Component First-Motion Polarity Prediction in Downhole Microseismic Arrays*.

## Quick start

Use a fresh Python 3.10 environment. From this directory, run

```shell
python -m pip install -r requirements.txt
python train.py
python reproduce.py
```

The training script generates a small two-event array in memory and checks a joint optimization step on CPU. It does not modify the released model. The reproduction command retrieves the public inputs, runs the frozen checkpoint and computes the field results. It selects CUDA if available. Use `python reproduce.py --device cpu` for CPU inference.

The reference run used Python 3.10.19, PyTorch 2.11.0+cu128, FP32, and an NVIDIA RTX 5060 Ti. To use that PyTorch build, install it before the other requirements.

```shell
python -m pip install torch==2.11.0 --index-url https://download.pytorch.org/whl/cu128
python -m pip install -r requirements.txt
```

Allow at least 2 GB of free space for the replay, in addition to the environment. Download speed depends on the archives. GPU inference on the reference machine took about 2–3 minutes excluding downloads and scoring. Different hardware, library versions or floating-point rounding can affect picks near a threshold. The verifier stops on a mismatch and retains the computed tables.

## Original public sources

* [NETL Energy Data eXchange, MSEEL MIP Microseismic Data](https://edx.netl.doe.gov/dataset/mseel-mip-microseismic-data). The script requests the MIP-3H location ZIP and the relevant ranges of 3H_SEGY.zip inside microseismic.zip. These cover the selected records from 9–15 November 2015 UTC.
* [AMBER v1, Zenodo](https://doi.org/10.5281/zenodo.18944111). The reference arrival catalog and layered velocity model come from amber_raw_segys.zip.

The archives remain with their providers. Follow their terms and cite the original sources. No waveforms, arrival or polarity labels, location catalogs or prediction tables are distributed here. The two small CSV manifests contain acquisition and selection indices. `windows.csv` locates 508 compressed blocks and pins both compressed and transformed waveform digests. `index.csv` selects 955 zero-based AMBER catalog rows and maps source intervals to the instrument clock. The earliest sample is zero and stop indices are exclusive. Receiver coefficients in `calibration.py` transform instrument traces into the published component frame.

### Resuming and offline replay

```shell
python reproduce.py --download-only
python reproduce.py --offline
```

Re-run the download command to reuse verified blocks. The normal download uses HTTP byte ranges, about 680 MB total. If the provider returns 403, rate limits access, or ignores range requests, wait and resume or obtain the original archives through the links above. The following command uses the full local archives without contacting the network.

```shell
python reproduce.py --offline --edx /path/to/microseismic.zip --amber /path/to/amber_raw_segys.zip
```

Alternatively, place the original `locations.zip` (the nested Microseismic Locations for MIP-3H.zip), `MSEEL_3H.Catalog.csv` and `MSEEL.Vmodel.csv` in `work/`, then run

```shell
python reproduce.py --offline --archive /path/to/3H_SEGY.zip
```

Use `--work PATH` to change the local cache and output directory. If a repository updates its archives, the code rejects inputs whose hashes differ from the pinned version.

## Field protocol

1. Decode 36 traces per record at 2 kHz and restore ENZ order. The frozen epoch-10 network runs on 5,846 overlapping 4,000-sample windows with a stride of 1,550 samples. It receives no reference picks. The source intervals define the evaluation coverage.
2. Pool local maxima at probability 0.90 or greater across overlapping windows. Within a receiver and phase retain the stronger peak when two are less than 10 ms apart. Match to the public arrivals within ±10 ms, maximizing the number of one-to-one matches before minimizing absolute timing error. MAE uses matched arrivals only.
3. Read the positive sign probabilities at each matched automatic P arrival and the next two samples. Classify each component from their mean. No polarization screening is used. For a waveform reference, use the first sustained excursion after the catalog P pick with at least two same-sign samples, an initial amplitude of three noise scales and a peak of five noise scales. Require all three signs to agree.
4. Reconstruct event associations from the source times, stage, and direct-ray residuals in the published layered velocity model. Check both E–Z and N–Z products against source–receiver direction, excluding the unoriented receiver and small projections. This tests relative signs. A simultaneous reversal of all three signs leaves these products unchanged.

## Verification

The computed outputs in `work/` are `picks.csv`, `matched.csv`, `polarity.csv` and `metrics.json`. The regression test checks the following targets after inference and scoring.

| Quantity | Expected |
|---|---:|
| Files with reference arrivals | 541 |
| Events with at least four matched arrivals | 920 / 954 |
| Of those events, both phases represented | 871 |
| P matches / references | 8,600 / 9,577 |
| S matches / references | 9,715 / 10,796 |
| P / S matched MAE in ms | 1.172462 / 1.398587 |
| Matches / retained peaks | 18,315 / 27,966 |
| Unique operator associations | 604 |
| All three signs agree with clear waveform onsets | 2,802 / 3,252 |
| Both relative signs agree with geometry | 3,981 / 5,050 |

The event count measures catalog coverage in the selected records. The geometry comparison does not measure back-azimuth errors. This release covers the MIPP-DH field rows only. The internal 369-window benchmark, independently trained ablations and third-party model comparisons require additional inputs and are outside this replay.

## Training interface

`python train.py --data PATH --device cuda --epochs 1` trains from scratch on user-prepared NPZ arrays and writes `trained.pt` exclusively. Use one array view per file. Provide waveform [R,3,T] in ENZ order, stations [R], picks [R,2,K] in samples for P then S with −1 padding, supervision_mask [R,T] as booleans, polarity_labels [R,3] for the first P slot (0 positive, 1 negative, −1 unknown), and polarity_tier [R,3] (0 ignored, 1 full weight, 2 half weight). R counts valid receivers. The portable loop illustrates the architecture and losses with one view per update. The paper used distributed training with gradient accumulation and a separate validation procedure. The original private training views and annotations are not supplied.

## License

The authors' code and `mippdh.pt` are licensed under [Apache-2.0](LICENSE). Third-party data, dependencies and external models retain their own terms.
