# BSM3G Coffea

[![Codestyle](https://img.shields.io/badge/code%20style-black-000000.svg)](https://github.com/psf/black)


Python package that uses a columnar framework to process input tree-based [NanoAOD](https://twiki.cern.ch/twiki/bin/view/CMSPublic/WorkBookNanoAOD) files using the [coffea](https://coffeateam.github.io/coffea/) and [scikit-hep](https://scikit-hep.org) Python libraries.

- [Setting up the environment](#Setting-up-the-environment)
- [Input filesets](#Input-filesets)
- [Workflows](#Workflows)
- [Local testing](#local-testing)
- [Submit Condor jobs](#Submit-Condor-jobs)
- [Postprocessing](#postprocessing)
- [Code style](#code-style)

## Setting up the environment

**1. Log in to lxplus and clone the repository**

If you haven't done so already:
```bash
ssh <your_username>@lxplus.cern.ch

git clone -b coffea-2026 https://github.com/deoache/bsm3g_coffea.git
cd bsm3g_coffea
```

**2. Initialize a valid CMS grid proxy**

To access remote datasets via xrootd, you need a valid grid proxy.

To generate the proxy:
```bash
voms-proxy-init --voms cms
```
If you're not registered in the CMS VO, follow these [instructions](https://twiki.cern.ch/twiki/bin/view/CMSPublic/SWGuideLcgAccess) to request access.


**3. Initialize the environment**

Run the following command
```bash
source setup.sh
```
This loads the CERN LCG_110 environment, which provides the required software stack, including Coffea 2026.5.0.

The setup script also ensures that the rucio-clients package is available. If it is not already installed, it is automatically installed in a local directory.

The environment must be initialized in each new shell session before running the analysis.


## Input filesets

Supported campaigns: `2016preVFP`, `2016postVFP`, `2017`, `2018`, `2022preEE`, `2022postEE`, `2023preBPix`, `2023postBPix`, `2024`, and `2025`. Run 2 uses NanoAODv9, 2022–2023 use NanoAODv12, and 2024–2025 use NanoAODv15. The 2025 configuration reuses Summer24 MC with the appropriate campaign corrections.



For each data-taking year or simulation campaign, the corresponding configuration file in
[`analysis/filesets/<year>_<nano version>.yaml`](analysis/filesets)
defines the datasets to be processed.

```yaml
SingleMuonF:
  era: F
  process: Data
  key: muon
  query: SingleMuon/Run2017F-UL2017_MiniAODv2_NanoAODv9-v1/NANOAOD
  xsec: null
DYJetsToLL_inclusive_50:
  era: MC
  process: DYJetsToLL
  key: dy_inclusive
  query: DYJetsToLL_M-50_TuneCP5_13TeV-amcatnloFXFX-pythia8/RunIISummer20UL17NanoAODv9-106X_mc2017_realistic_v9-v2/NANOAODSIM
  xsec: 6025.6
signal_Wpb_MuNu_M300:
  era: MC
  process: Wpb_MuNu_M300
  key: Wpb_MuNu_M300
  query: Wpb_MuNu_M300/crendonh-RunIISummer20UL17_NanoAODv9_Wpb_MuNu_M300-00000000000000000000000000000000/USER
  xsec: 1.0
```

- **`era`**: The dataset era. For real data, this is the run period letter (e.g. B, F, etc.). For Monte Carlo, use "MC"
- **`process`**: Name of the process, used in postprocessing to group related datasets into the same physical category (e.g. DYJetsToLL across multiple HT bins).
- **`key`**: Category identifier linking the dataset to workflow definitions under `datasets` (see next section)
- **`query`**: CMS DAS path used to locate and fetch the dataset
- **`xsec`**: Cross section in picobarns (pb). Must be null for real data, and specified for Monte Carlo samples so that event weights can be normalized to luminosity.

- **`kfactor`**: Optional multiplicative correction to the MC cross section, applied during postprocessing only when `--kfactor` is enabled.
- **`key: null`**: Excludes a dataset from normal workflow selection.

File discovery uses Rucio by default; `--das` selects DAS instead. For example:

```bash
python3 fetch.py --year 2022preEE --das
```

The workflows using DY HT stitching select inclusive events with `LHE.HT < 100` GeV and use the enabled HT-binned samples above that boundary. Keep the dataset keys and stitching selections consistent for each campaign.

These fileset definitions are the entry point for the analysis: they control which datasets are included, how they are grouped, and how they are weighted, ensuring a transparent and reproducible workflow across different campaigns.

## Workflows

A workflow defines the full configuration of an analysis: which datasets are used, how objects and events are selected, which corrections and weights are applied, and which histograms are produced. Workflows are stored as YAML files in the [`analysis/workflows`](analysis/workflows) directory.

Each workflow YAML is organized into the following main sections:

- **`datasets`**: which samples to run over (referencing dataset *keys* defined in the filesets)
- **`object_selection`**: how to build and filter physics objects (muons, electrons, jets, etc.)
- **`event_selection`**: event-level cuts, triggers, and category definitions
- **`corrections`**: physics corrections and event weights
- **`histogram_config`**: definition of output histograms

Together, these sections control the full behavior of the analysis pipeline.

Selected available workflows (see `analysis/workflows/` for the full list):

* [ztomumu](analysis/workflows/ztomumu.yaml)
* [ztoee](analysis/workflows/ztoee.yaml)
* W'+b
    * $t\bar{t}$ estimation
        * [2b1mu](analysis/workflows/2b1mu.yaml)
        * [2b1e](analysis/workflows/2b1e.yaml)
        * [1b1mu1e](analysis/workflows/1b1mu1e.yaml)
        * [1b1e1mu](analysis/workflows/1b1e1mu.yaml)
    * QCD estimation
        * [qcd_tf_mu](analysis/workflows/qcd_tf_mu.yaml)
        * [qcd_tf_ele](analysis/workflows/qcd_tf_ele.yaml)
        * [qcd_mu](analysis/workflows/qcd_mu.yaml)
        * [qcd_ele](analysis/workflows/qcd_ele.yaml)
* VBF SUSY
    * [zplusjets_central](analysis/workflows/zplusjets_central.yaml)
    * [zplusjets_vbf](analysis/workflows/zplusjets_vbf.yaml)
    * [wplusjets_central](analysis/workflows/wplusjets_central.yaml)
    * [wplusjets_vbf](analysis/workflows/wplusjets_vbf.yaml)


<details>
  <summary><b>Click here to display Workflow documentation</b></summary>

#### `datasets`

This section specifies which datasets will be processed by the workflow. Instead of repeating full dataset definitions, it simply lists the **keys** defined in the fileset YAML files.

```yaml
datasets:
  data:               # Keys of real data samples
    - electron
  mc:                 # Keys of background samples
    - dy_inclusive
    - singletop
    - tt
    - wjets_ht
    - diboson
  signal:             # Keys of signal samples
    - Wpb_MuNu_M300
    - Wpb_MuNu_M400
    - Wpb_MuNu_M600
```
- Each entry corresponds to the `key` field defined in the fileset configuration
- The job submission script `runner.py` reads this list to determine which samples to run for the workflow


#### `object_selection`

This section defines how physics objects (muons, electrons, jets, dileptons, etc.) are selected within the workflow.
Each object is built starting from a **NanoAOD collection** or from a **custom selection function**, and then filtered with a set of cuts.

```yaml
object_selection:
  muons:
    field: events.Muon
    cuts:
      - events.Muon.pt > 10
      - np.abs(events.Muon.eta) < 2.4
      - working_points.muon_iso(events, 'tight')
      - working_points.muon_id(events, 'tight')
  electrons:
    field: events.Electron
    cuts:
      - events.Electron.pt > 10
      - np.abs(events.Electron.eta) < 2.5
      - working_points.electron_id(events, 'wp80iso')
      - delta_r_higher(events.Electron, objects['muons'], 0.4)
  dimuons:
    field: select_dimuons
    cuts:
      - objects['dimuons'].l1.delta_r(objects['dimuons'].l2) > 0.02
      - objects['dimuons'].l1.charge * objects['dimuons'].l2.charge < 0
      - (objects['dimuons'].p4.mass > 60.0) & (objects['dimuons'].p4.mass < 120.0)
```
* `field`: Defines the source of the object
    * A NanoAOD field such as `events.Muon`
    * A custom function such as `select_dimuons`, implemented as a method of the [`ObjectSelector` class](analysis/selections/object_selections.py)
Each selected object is stored sequentially in the dictionary `objects`, which allows referencing them later (e.g. `objects['dimuons']`)

* `cuts`: A list of object-level requirements. These can be:
    * Direct expressions using NanoAOD fields (`events.Muon.pt > 24`)
    * Conditions based on other selected objects (`objects['dimuons'].z.mass < 120.0`)
    * A working point function (`working_points.muon_iso(events, 'tight')`), defined in [analysis/working_points/working_points.py](analysis/working_points/working_points.py)

* Defining reusable masks with `add_cut`

    Instead of applying all cuts at once, you can define named masks that tag objects with different levels of quality. These masks can then be used later in the workflow.
    ```yaml
    muons:
        field: events.Muon
        add_cut:
          is_loose:
            - events.Muon.pt > 5
            - np.abs(events.Muon.eta) < 2.4
            - events.Muon.isGlobal | (events.Muon.isTracker & (events.Muon.nStations > 0))
          is_relaxed:
            - objects['muons'].is_loose
            - np.abs(events.Muon.sip3d) < 4
          is_tight:
            - objects['muons'].is_loose
            - objects['muons'].is_relaxed
            - events.Muon.isPFcand | ((events.Muon.highPtId > 0) & (events.Muon.pt > 200))
    zcandidates:
        field: select_zcandidates
        add_cut:
          is_ossf:
            - objects['zcandidates'].l1.pdgId == -objects['zcandidates'].l2.pdgId
          is_ss:
            - objects['zcandidates'].l1.pdgId == objects['zcandidates'].l2.pdgId
          is_sr:
            - objects['zcandidates'].is_ossf
            - (1*objects['zcandidates'].l1.is_tight + 1*objects['zcandidates'].l2.is_tight) == 2
          is_sscr:
            - objects['zcandidates'].is_ss
            - objects['zcandidates'].l1.is_relaxed
            - objects['zcandidates'].l2.is_relaxed
    ```



#### `event_selection`

This section defines **event-level requirements** and how they are grouped into **analysis regions (categories)**.
While `object_selection` filters individual particles, here we decide which *events* are kept for histogramming and further analysis.


```yaml
event_selection:
  hlt_paths:
    muon:                        # Dataset key (as defined in the fileset YAML)
      - SingleMu                 # Trigger flag (defined in analysis/selections/trigger_flags.yaml)
  selections:                    # Event-level selections
    trigger: get_trigger_mask(events, hlt_paths, dataset, year)
    trigger_match: get_trigger_match_mask(events, hlt_paths, year, events.Muon)
    lumi: get_lumi_mask(events, year)
    goodvertex: events.PV.npvsGood > 0
    two_muons: ak.num(objects['muons']) == 2
    one_dimuon: ak.num(objects['dimuons']) == 1
    leading_muon_pt: ak.firsts(objects['muons'].pt) > 30
    subleading_muon_pt: ak.pad_none(objects['muons'], target=2)[:, 1].pt > 15
  categories:
    base:                        # Named selection region
      - goodvertex
      - lumi
      - trigger
      - trigger_match
      - two_muons
      - leading_muon_pt
      - subleading_muon_pt
      - one_dimuon
```
- `hlt_paths`: Maps each dataset key (e.g. muon, electron) to the list of HLT trigger flags relevant for that dataset
    - Trigger flags are defined in [analysis/selections/trigger_flags.yaml](analysis/selections/trigger_flags.yaml)
    - For data: only the triggers listed under the corresponding dataset key are applied.
    - For MC: all triggers across datasets are combined with a logical OR (via [`get_trigger_mask()`](analysis/selections/trigger.py))
    - In addition, lepton–trigger object matching is enforced (via [`get_trigger_match_mask()`](analysis/selections/trigger.py)) to ensure selected leptons are consistent with the fired triggers.

- `selections`: Defines event-level cuts. Similarly to object selection, you can use any valid expression from a NanoAOD field or a custom event-selection function defined at [`analysis/selections/event_selections.py`](analysis/selections/event_selections.py)

- `categories`: Named groups of selections that define analysis regions
    - Each category is a list of selection keys.
    - These regions are used to fill histograms and run postprocessing.



#### `corrections`

This section specifies which **object-level corrections** and **event-level weights** should be applied.

```yaml
corrections:
  objects:
    - jets                 # JEC/JER
    - jets_veto            # Jets veto maps
    - muons                # Muon scale and resolution
    - electrons            # Electron scale and resolution
    - taus                 # Tau energy scale
    - met                  # MET phi modulation
  apply_obj_syst: true     # Apply object-level systematic variations
  event_weights:
    genWeight: true
    pileupWeight: true
    l1prefiringWeight: true
    partonshowerWeight: true
    muon:
      - id: tight
      - iso: tight
      - trigger: true
    electron:
      - id: false
      - reco: false
      - trigger: false
```
<br>

- [`apply_obj_syst`](analysis/processors/base.py): If true, object-level systematic variations (e.g., JEC/JER, MET, tau energy scale, muon rochester corrections) are automatically applied and propagated to downstream event-level calculations.
- Corrections are implemented through a set of utilities managed by two functions:
    - [`object_corrector_manager`](analysis/corrections/corrections_manager.py): applies object-level corrections (jets scale and smearing corrections, rochester correctiones etc.).
    - [`weight_manager`](analysis/corrections/corrections_manager.py): applies event-level weights (pileup, lepton identification efficiencies, etc.).

**Note**: Ensure that the working points used for object selection and event-level corrections (ID, isolation, etc.) are consistent!

<br>

<details>
  <summary><b>Click here to display Corrections documentation</b></summary>

**Object-level corrections**

Correction payload paths are centralized in [`correctionlib_files.py`](analysis/corrections/correctionlib_files.py). Campaign-dependent payloads are read from CVMFS or the local `analysis/data` directory as appropriate.

- **Jet energy corrections and resolution:** [`jec.py`](analysis/corrections/jec.py) and [`jec_params_correctionlib.yaml`](analysis/corrections/jec_params_correctionlib.yaml) configure JEC/JER using correctionlib payloads. The old serialized factories and text-based JEC payloads are no longer required. Jet corrections are propagated to MET.
- **Jet veto maps:** [`jetvetomaps.py`](analysis/corrections/jetvetomaps.py) applies campaign-dependent detector veto maps.
- **Muon momentum:** [`rochester.py`](analysis/corrections/rochester.py) handles Run 2 Rochester corrections and Run 3 momentum scale and resolution corrections.
- **Electron energy:** [`electron_ss.py`](analysis/corrections/electron_ss.py) handles Run 3 scale and smearing corrections.
- **Tau energy:** [`tau_energy.py`](analysis/corrections/tau_energy.py) applies the relevant tau energy corrections.
- **MET:** [`met.py`](analysis/corrections/met.py) handles MET corrections, including phi modulation where supported. The nominal object corrections are propagated to MET; object systematic variations are intended to vary one source at a time around the corrected nominal configuration.

**Event-level corrections**

The [`weight_manager`](analysis/corrections/corrections_manager.py) applies the weights enabled in the workflow, including generator weights, pileup, prefiring, parton shower, lepton efficiencies, b-tagging and other configured corrections. The correction payloads and working points must match the campaign and object selection.

Muon trigger efficiencies for the two-muon case use local correctionlib JSON maps generated from the official ROOT efficiency maps by [`build_muon_trigger_eff.py`](notebooks/build_muon_trigger_eff.py). Electron trigger event efficiencies are combined using the logical OR of eligible leptons. The 2025 electron trigger currently uses the 2024 payload as a provisional fallback. Two-muon trigger systematic variations currently use the nominal weight pending a validated uncertainty prescription.

ISR reweighting is disabled pending updated payloads.

**B-tagging**

The tagger is DeepJet for Run 2, ParticleNet for 2022–2023 and UParTAK4 for 2024–2025. Working points are read from the campaign-specific BTV correction payloads. The event weight uses the MC tagging efficiencies and scale factors for tagged and untagged jets:

$$w = \prod_{i=\mathrm{tagged}} SF_i \prod_{j=\mathrm{untagged}} \frac{1-SF_j\varepsilon_j}{1-\varepsilon_j}.$$

MC efficiencies must be derived for the relevant workflow, category, working point and campaign before applying these weights. The notebook [`btag_eff.ipynb`](notebooks/btag_eff.ipynb) and the CLI share the implementation in [`btag_eff.py`](notebooks/btag_eff.py).

```bash
python3 notebooks/btag_eff.py --workflow btag_eff_zplusjets_central --year 2024 --input /path/to/outputs
```

Use `--help` for the input options. By default the script writes test efficiency payloads; use `--write-production` only after validating the results. Dedicated 2025 efficiency payloads must be validated before production use.

</details>

<br>

### `histogram_config`

The `histogram_config` defines the histograms that the processor will produce. It specifies which variables to histogram, their binning, labels, and how axes are grouped. It also handles systematic uncertainties and weighted events.

```yaml
histogram_config:
  add_syst_axis: true        # Add a "variation" axis to include systematic uncertainties
  add_weight: true           # Use weighted histograms (hist.storage.Weight)
  flow: true                 # Whether to include underflow/overflow bins
  axes:                      # Dictionary of axis definitions (one per variable)
    <axis_name>:
      type: <AxisType>       # One of: Regular, Variable, Integer, IntCategory, StrCategory
      ...                    # Parameters depending on the type
      label: <str>           # Axis label for plots
      expression: <str>      # Python expression evaluated using objects or events
  layout:                    # Defines how axes are grouped into histograms
    <histogram_name>:
      - <axis_name_1>
      - <axis_name_2>
```
<br>

The configuration consists of several sections:
| Option          | Type | Description                                                                                                           |
| --------------- | ---- | --------------------------------------------------------------------------------------------------------------------- |
| `add_syst_axis` | bool | Add a `StrCategory` axis called `"variation"` to store systematics (e.g., `"nominal"`, `"pileupUp"`, `"pileupDown"`). |
| `add_weight`    | bool | Use weighted histograms via `hist.storage.Weight()` to propagate statistical uncertainties from weighted events.      |
| `flow`          | bool | underflow and overflow events are placed in the first/last bin.                                                                    |

<br>

**Axes definitions**: Each axis corresponds to one variable and defines how it is binned and labeled. Supported axis types are:

| Type          | Description                                                                                     | Required Fields                                      |
|---------------|-------------------------------------------------------------------------------------------------|------------------------------------------------------|
| `Regular`     | Fixed-width bins over a continuous range                                                        | `bins`, `start`, `stop`                              |
| `Variable`    | Custom bin edges over a continuous range                                                        | `edges`                                              |
| `Integer`     | Integer range for discrete binning (e.g. multiplicities)                                        | `start`, `stop`                                      |
| `IntCategory` | Discrete categories (e.g. 0, 4, 5 for jet flavor), optionally with growing capability            | `categories`, `growth` (optional, default `false`)   |
| `StrCategory` | String-labeled categories, typically for systematics or selections                              | `categories`, `growth` (optional, default `false`)   |


- **Expression**: Each axis must define an `expression` field, which is a Python expression evaluated using `events` or `objects`.
- **Layout**: The layout defines how axes are combined into histograms
    - If set to `"individual"`, each axis is turned into a separate 1D histogram.
      - If a dictionary is provided, e.g:
        ```yaml
        layout:
          muon:
            - muon_pt
            - muon_eta
            - muon_phi
        ```
        a multi-dimensional histogram is built (make sure the axes have the same dimensionality)

More info on Hist histograms [here](https://hist.readthedocs.io/en/latest/)

</details>
<br>

## Local testing

Use the standalone [`tester.py`](tester.py) from the repository root. It contains a catalog of representative ROOT files and does not require generating a production fileset first. It automatically detects the execution site; use `--site` to override it if necessary. On lxplus, initialize the environment and grid proxy as described above. On Coffea-Casa, use the provided compatible environment.

```bash
python3 tester.py --help
python3 tester.py --list-years
python3 tester.py --year 2022preEE --kind mc --list-datasets
python3 tester.py --workflow ztomumu --year 2022preEE --kind mc
python3 tester.py --workflow ztoee --year 2024 --kind data
python3 tester.py --workflow 2b1mu --year 2022preEE --kind mc --executor futures
python3 tester.py --workflow ztomumu --year 2022preEE --kind mc --output-format parquet
```

| Option | Description |
| --- | --- |
| `--workflow`, `--year`, `--kind` | Select workflow, campaign and data or MC. |
| `--dataset` | Select an exact dataset name from the catalog; defaults to the first available. |
| `--file` | Override the ROOT input (repeatable); requires `--dataset`. |
| `--executor` | `iterative` (default) or `futures` (four workers). |
| `--site` | Automatic detection by default; see `--help` for overrides. |
| `--output-format` | `coffea` (default) or `parquet`. |
| `--chunksize` | Target chunk size (default 100000 events). |
| `--maxchunks` | Default 1; use 0 to process all chunks. |

The actual chunk size can differ when aligned to ROOT clusters. Tests print metadata, cutflows and histogram information; outputs are kept under `test/tester/`. Select a dataset appropriate to the workflow: the default representative file is not necessarily suitable for every selection. Successful smoke tests do not replace physics validation.

## Submit Condor jobs

Choose the production output format with `--output_format`:

| Format | Production output | Postprocessing |
| --- | --- | --- |
| `coffea` (default) | Histograms and normalization metadata in `.coffea` files. | Local or distributed histogram accumulation. |
| `parquet` | Selected event variables and weights in Parquet files, with accompanying `.coffea` metadata files. | Distributed Parquet merging and histogram filling. |

### Run all datasets selected by a workflow

Produce Coffea histograms:

```bash
python3 runner.py --workflow ztomumu --year 2022preEE --output_format coffea --submit --eos
```

Produce event-level Parquet files:

```bash
python3 runner.py --workflow ztomumu --year 2022preEE --output_format parquet --submit --eos
```

### Run a specific dataset

```bash
# Coffea output
python3 submit_condor.py --workflow ztomumu --dataset DYJetsToLL_inclusive_50 --year 2022preEE --output_format coffea --submit --eos

# Parquet output
python3 submit_condor.py --workflow ztomumu --dataset DYJetsToLL_inclusive_50 --year 2022preEE --output_format parquet --submit --eos
```

For Parquet production, nominal files contain selected variables and event weights, including configured weight variations. When `apply_obj_syst: true` is enabled in the workflow, object systematic variations are produced separately for MC. Keep the accompanying original Coffea files: their generator sum of weights and cutflow metadata are required for postprocessing.

Use separate output labels or directories when producing both formats for the same workflow and campaign to avoid mixing outputs. Select the corresponding `--output_format` when running [`run_postprocess.py`](run_postprocess.py), as described in [Postprocessing](#postprocessing).

Use `--das` for DAS discovery or `--rucio` for the default Rucio discovery, `--global` to use the global XRootD redirector, and `--eos` to store outputs on EOS. The executor determines the resource requests automatically: iterative jobs request one CPU and 3000 MB; futures jobs request four CPUs and 12000 MB. Bad files are not silently skipped. The batch wrapper initializes LCG_110.

Use `--help` on `runner.py` and `submit_condor.py` for all options, including the output format and file partitioning.

### Monitor and recover jobs

```bash
watch condor_q
python3 jobs_status.py --workflow ztomumu --year 2022preEE --eos
python3 jobs_status.py --help
```

The status script identifies missing outputs and supports resubmission, executor updates and fileset recovery. `--reset` resets job bookkeeping while preserving shared fileset information; `--deep-reset` also removes shared campaign fileset/site information. Check for active jobs and inspect existing outputs before resetting or resubmitting. These operations do not automatically invalidate existing physics outputs.

## Postprocessing

[`run_postprocess.py`](run_postprocess.py) supports both histogram-based Coffea outputs and event-level Parquet outputs. Select the format used during production with `--output_format coffea` (default) or `--output_format parquet`. EOS is the default output location.

Postprocessing consists of two stages: dataset-level accumulation or histogram filling, followed by luminosity normalization and grouping by physics process. Distributed processing is managed by [`condor.py`](analysis/postprocess/condor.py).

### Coffea: local accumulation

Accumulate the original histogram and metadata outputs locally:

```bash
python3 run_postprocess.py --workflow ztomumu --year 2022preEE --output_format coffea --postprocess --save --plot --log --eos
```

This preserves the original local Coffea workflow and does not submit HTCondor jobs.

### Coffea: distributed accumulation

Use `--submit` to accumulate the original Coffea outputs in parallel, with one HTCondor job per dataset requiring processing:

```bash
python3 run_postprocess.py --workflow ztomumu --year 2022preEE --output_format coffea --postprocess --submit --save --plot --log --eos
```

### Parquet: distributed merging and histogram filling

```bash
python3 run_postprocess.py --workflow ztomumu --year 2022preEE --output_format parquet --postprocess --plot --log --report --eos
```

For single-campaign Parquet postprocessing, HTCondor submission is enabled automatically; specifying `--submit` explicitly is also supported. Each dataset job:

1. Merges nominal Parquet shards by category and shifted shards by systematic variation and category, when required.
2. Reads the merged Parquets in batches and fills individual histograms using the workflow histogram configuration.
3. Fills nominal and weight systematic histograms from nominal Parquets and object systematic histograms from shifted Parquets. Weight variations are total alternative event weights, not ratios; object shifts use their stored nominal event weight.
4. Accumulates normalization metadata from the original Coffea files and saves the unnormalized dataset histograms and metadata.

Incremental merging and batch-based filling avoid loading an entire dataset into memory. The original Coffea metadata files must be retained, including for Parquet productions: the generator sum of weights used for normalization must not be reconstructed from selected Parquet events.

Datasets without nominal Parquet shards are treated as empty nominal selections, with a warning. Verify production completeness and the corresponding cutflows before accepting these datasets as genuinely empty.

#### Parquet options

| Option | Description |
| --- | --- |
| `--skipmerging` | Reuse existing valid, up-to-date merged Parquets without merging again. Missing or outdated merged inputs must be recovered before their dataset histograms can be rebuilt in this mode. |
| `--skipshifts` | Exclude object systematic variations while retaining nominal histograms and weight systematic variations. Does not delete existing shifted Parquets. |
| `--hist-batch-size` | Number of rows per batch for Parquet processing (default: 50000). |

The options can be combined. For example, to refill histograms without object shifts using existing merged nominal Parquets:

```bash
python3 run_postprocess.py --workflow ztomumu --year 2022preEE --output_format parquet --postprocess --skipmerging --skipshifts --log --report
```

To restore the full systematic inventory without merging again:

```bash
python3 run_postprocess.py --workflow ztomumu --year 2022preEE --output_format parquet --postprocess --skipmerging --plot --log --report
```

If no shifted inputs are discovered, object shifts are automatically skipped. Check that this is consistent with the production configuration.

### Distributed execution and recovery

Distributed Coffea and Parquet postprocessing share the same execution model:

1. Discover original inputs and validate existing merged Parquets (when applicable) and dataset histogram outputs in EOS.
2. Ask whether to submit jobs for missing, incompatible or outdated outputs. Submission is asynchronous; the main process does not wait for all jobs to finish.
3. Validate available outputs again and ask whether to proceed with normalization and process grouping. If no valid dataset histograms exist, the invocation exits without normalization.
4. Rerun the same command after jobs finish to collect the results. Valid outputs can be reused; missing or outdated datasets can be recovered independently.

Workers request four CPUs and 12000 MB, use the `longlunch` job flavour and initialize LCG_110. They require access to the repository and input/output paths. A grid proxy is not requested by these postprocessing jobs for personal EOS outputs; remote NanoAOD production has separate access requirements.

Use `condor_q` and the worker logs to monitor jobs. Output availability is determined from EOS files rather than the Condor queue or history. Avoid submitting duplicate jobs while a previous submission is still running.

The output directory contains the following intermediate and final files (the `nominal` and `shifts` directories apply to Parquet):

```text
<output_dir>/
  nominal/<category>/<dataset>.parquet
  shifts/<variation>/<category>/<dataset>.parquet
  histograms/<dataset>.coffea
  <year>_processed_histograms.coffea
```

HTCondor manifests, submission files and logs are stored separately in the repository on AFS, under `condor/postprocess/<workflow>/[<label>/]<year>/<run_id>/` and `condor/logs/postprocess/<workflow>/[<label>/]<year>/<run_id>/`. Original production outputs are retained.

**Partial results and reuse:** normalization can proceed with only the currently valid datasets if explicitly approved. Partial results are not a complete physics prediction. The canonical final histogram file is overwritten by subsequent normalization, and dataset histogram caches are reused or replaced according to their validity and shift configuration. Save separate copies before comparing different configurations or partial and complete results. Keep inputs and workflow configuration fixed during comparisons; output validation is not a substitute for checking production completeness or physics correctness.

### Normalization and grouping

Both formats use the same normalization and process grouping stage. MC histograms and cutflows are scaled using the configured cross section and the original generator sum of weights, then datasets are combined by `process`. Data are not luminosity-scaled.

$$w = \frac{\mathcal{L}\sigma}{\sum w_{\mathrm{gen}}}.$$

The final grouped histograms are saved as `<year>_processed_histograms.coffea`; `--save` additionally saves intermediate normalized histograms for reuse. Use `--kfactor` to multiply the configured cross section by the optional dataset k-factor. Datasets without a k-factor retain their original cross section. Cross sections for statistical extensions must be configured consistently with independent dataset normalization.

### Combine campaigns and plot

First postprocess both constituent campaigns using consistent configurations. Then run, for example:

```bash
python3 run_postprocess.py --workflow ztomumu --year 2022 --postprocess --save --plot --log --eos
```

Combined years `2016`, `2022` and `2023` use the saved campaign results. `--submit` is only available for single campaigns with `--postprocess`. Use the same workflow, output label, histogram layout, systematic configuration and k-factor convention across campaigns. Use `--report` for the results report, `--blind` to hide data, `--no_ratio` to disable ratio plots, and `--extension png` for PNG plots (PDF is the default). Results are written to the corresponding output directory.