# Changelog

All notable changes to mAIcrobe will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.0.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [1.4.0] - New release

### Added
- Optional cell width and length measurement in `compute_cells` (`Shape_Analysis`), adapted from [MicroMorph](https://github.com/HoldenLab/micromorph) by Simone Coppola and Seamus Holden (integrated by Angelina Panepucci): cell boundary detection, medial axis computation, smoothing and extension, and width fitting from either the membrane fluorescence image (with PSF correction) or a phase contrast image (`Shape_Fit_Type`)
- Optional `Phase_Contrast_Image` input in `compute_cells`, used when `Shape_Fit_Type` is `phase`
- New per-cell statistics `Width`, `Length` and `Shape Analysis Status` (`computed`, `failed`, or `not computed`); `Width` and `Length` are also shown in reports
- napari notice asking users to cite the MicroMorph preprint (https://www.biorxiv.org/content/10.64898/2025.12.05.692496v2) whenever Shape Analysis runs, plus a matching README section

### Changed
- When Shape Analysis is enabled, `Area` is reported in physical units (scaled by `Pixel_size`²) and `Perimeter` is measured along the smoothed cell boundary
- Added `lmfit` and `shapely` as project dependencies

## [1.3.0] - New release

### Added
- Optional DNA channel intensity measurement in `compute_cells` (`Measure_DNA_Signal`): computes a full set of membrane-style statistics (`DNA Baseline`, `DNA Cell/Membrane/Cytoplasm/Septum Median`, `DNA Fluor Ratio*`) on the DNA channel, reusing the cell/membrane/septum/cytoplasm masks already derived from the membrane channel segmentation
- `DNA Percentile Median` per-cell statistic (`DNA_Percentile`, default top 10%): median of the brightest fraction of DNA-channel pixels in each cell, so a small but bright, concentrated DNA focus (e.g. a condensed nucleoid) is not diluted out by an otherwise dim or leaky cell
- Automatic `DNA Population` classification: Isodata-thresholds `DNA Percentile Median` across all cells in the image to split them into DNA-positive/DNA-negative groups without manual threshold selection
- Optional Gaussian smoothing of the segmentation input image in `compute_label`, to prevent a septum from being read as a cell boundary
- Optional post-segmentation merging of septated cell masks in `compute_label` (`merge_septated_cells`), based on solidity, aspect ratio, and contact-width heuristics

### Changed
- Pinned `ncolor<2` as a project dependency to avoid an Omnipose import failure (ncolor 2.0+ removed `unique_nonzero`, used by `cellpose_omni` at import time)

### Fixed
- `filter_cells` widget no longer crashes when a selected property column contains only `NaN` or a single repeated value (e.g. DNA stats before DNA measurement is enabled); slider bounds now fall back to a safe default range instead of erroring

### Tests
- Added automated tests for the `compute_label` widget

## [1.1.0] - New release

### Added
- Omnipose segmentation algorithm in the `compute_label` widget, with pretrained ("bact_phase_omni", "bact_fluor_omni") and custom model options
- "Prepare layers" widget to squeeze singleton dimensions and convert xarray layers to NumPy before segmentation, without overwriting original layers
- `Septum Status` per-cell property (`not_attempted` / `detected` / `detection_failed`) reporting the outcome of septum detection

### Changed
- Septum detection no longer crashes analysis on failure: `recursive_compute_sept`/`recursive_compute_opensept` retry with a smaller inner mask thickness and fall back to the "Box" algorithm, consolidating error handling into single `IndexError`/`ValueError` and `RuntimeError` handlers
- On failed septum detection, septum-derived statistics (`Septum Median`, `Fluor Ratio*`) are now recorded as `NaN` instead of raising an exception
- Added `omnipose` (>=1.1.4,<2) as a project dependency

### Fixed
- Guarded against empty Isodata threshold inputs and out-of-bounds line-mask indexing during septum detection

### Documentation
- Documented the "Prepare layers" widget and Omnipose segmentation in the API reference and segmentation guide
- Documented the new `Septum Status` property and updated septum-related stats description in the cell analysis guide

### Tests
- Updated automated tests to match the fixed septum detection signature, the new Omnipose widgets, and the renamed `cellpose_models` import in `segmentation.py`

## [0.1.0] - New release

### Added
- Timelapse image support for segmentation and analysis workflows
- Optional timelapse label reassignment to stabilize IDs across consecutive frames
- Optional timelapse image registration before segmentation
- Batch analysis workflow for processing one root folder containing multiple FoVs
- New documentation pages for timelapse and batch workflows

### Changed
- Updated bundled *E. coli* antibiotic phenotyping classification model
- Expanded API reference for timelapse and batch-related modules

### Fixed
- Multiple bug fixes across widget and analysis workflows

### Tests
- Added and updated automated tests for timelapse, label assignment, and batch analysis paths

## [0.0.2] - New release

### Added
- Comprehensive documentation overhaul and updated README
- User guide documentation
- Tutorials and API reference documentation
- Contributing guidelines and development setup instructions
- Compute_label widget enhancements - pretrained models for StarDist2D and U-Net
- Compute_cells widget enhancements - new pretrained classification model
- Other minor improvements and bug fixes

### Changed
- README.md completely rewritten
- Documentation structure reorganized with user-friendly navigation
- Enhanced project description and value proposition

### Documentation
- Added getting started guide with step-by-step tutorial
- Added generate training data documentation with screenshots
- Added notebooks for StarDist segmentation and cell classification
- Created comprehensive segmentation guide
- Detailed cell analysis documentation
- Cell classification guide with model descriptions
- API reference
- Basic workflow tutorial for new users

## [0.0.1] - Initial Release

### Added
- Core napari plugin functionality
- Three main widgets:
  - `compute_label`: Cell segmentation using StarDist2D, Cellpose, or custom U-Net models
  - `compute_cells`: Comprehensive cell analysis with morphological measurements and optionally deep learning classification
  - `filter_cells`: Interactive cell filtering based on computed statistics
- Deep learning cell classification with 6 pre-trained TensorFlow models for cell cycle determination in *S. aureus*:
  - S.aureus DNA+Membrane (Epi/SIM)
  - S.aureus DNA-only (Epi/SIM)
  - S.aureus Membrane-only (Epi/SIM)
- Sample _S. aureus_ datasets for testing:
  - Phase contrast images
  - Membrane fluorescence (Nile Red)
  - DNA fluorescence (Hoechst)
- Morphological analysis with scikit-image regionprops
- Multi-channel colocalization analysis
- HTML report generation with statistics and visualizations
- CSV data export for further analysis
- Support for custom Keras models for cell classification and U-Net segmentation

### Features
- **Cell Segmentation**: StarDist2D, Cellpose, custom U-Net and traditional thresholding methods with watershed
- **Morphometry**: Comprehensive shape and size analysis
- **Classification**: Single cell classification using pre-trained models (S. aureus cell cycle) or custom trained ones
- **Filtering**: Interactive filtering of cell populations
- **Reporting**: HTML reports and CSV exports
- **Custom Models**: Support for user-trained classification models

---


## Contributing

We welcome contributions! See [CONTRIBUTING.md](CONTRIBUTING.md)

## Support

- **Documentation**: Complete guides at [mAIcrobe docs](docs/)
- **Issues**: Report bugs via [GitHub Issues](https://github.com/HenriquesLab/mAIcrobe/issues)
- **Email**: Contact maintainers for security issues or collaboration

---

*This changelog is updated with each release to help users understand what has changed and how to adapt their workflows accordingly.*
