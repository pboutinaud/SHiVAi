# Changelog

All notable changes to the SHiVAi project will be documented in this file.

## [Unreleased]

**Added:**

- `shiva_web_report` CLI: an interactive HTML report of a results folder (subject index; synced T1/FLAIR/SWI viewers with marker overlays; per-marker cluster lists with volume, region and position that move the viewers to the selected cluster and show it zoomed). Static files that open from disk, with the NiiVue viewer bundled; no server or network access. Clusters can be removed or split (by drawing a freehand outline or an ellipse on the zoomed view, which enlarges while splitting) after review, and the cleaned cluster map saved as `.nii.gz`. `--link_images` reads the images from the results folder (served locally) instead of copying them into the report.

## [v0.6.4] - 2026-11-17

**Added:**

- `shiva_download` CLI and Apptainer/Docker wrapper for downloading model versions, with download progress and automatic model descriptor/configuration setup
- Region-aware cluster labeling that splits clusters across brain regions, including the hemispheres, cerebellum, and brainstem

**Fixed:**

- Subject/session handling across BIDS input discovery, workflow outputs, and reuse of preprocessed results
- Workflow connections for preregistered FLAIR inputs
- Region assignment for clusters spanning multiple brain regions or extending beyond the brain mask
- Workflow graph generation issues caused by node names and SVG creation

**Changed:**

- Prediction cluster and regional biomarker volumes now use image voxel dimensions instead of voxel counts
- Reduced Docker build disk usage by removing ANTs in the same build step

## [v0.6.3] - 2026-10-22

**Added:**

- Full system for specifying ANTs Registration parameters in the configuration file (.yaml)

**Fixed:**

- Corrected default parameters for ANTs registration that were previously causing misalignment issues

## [v0.6.2] - 2026-09-08

**Fixed:**

- Fixes edge cases that made the pipeline crash
- Fixes shiva masking scheme bug linked to optimised storing of intermediate results

**Added:**

- A `--version` argument to display the current version of the SHiVAi project

## [v0.6.1] - 2026-09-08

**Fixed:**

- Debug prediction node when sessions in input structure
- Finally properly output the raw prediction maps in the correct subject-specific directory

**Added:**

- New `--bcg_ratio` argument to control the ratio of background (CSF) to cluster volume for filtering false-positive clusters
- New foldwise prediction output containing the raw prediction maps for each fold, saved alongside the mean predictions in NIfTI format

## [v0.6.0] - 2026-09-03

**Added:**

- Post-processing rerun pipeline: ability to re-run post-processing based on previous run results
- Session/visit management support in input parsing
- Cluster resampling back to native space/resolution with volume preservation
- `shivai` command alias for `shiva`
- `shiva_resample` command for manual cluster resampling
- `shiva_postproc` command for running the Shivai post-processing logic on arbitrary data
- Stacked per-fold prediction maps saved alongside mean predictions in NIfTI format (only in intermediate results for now)
- Nightly and manually triggered Docker image CI workflows

**Fixed:**

- Percentile calculation in normalization function to ensure valid range
- Output processing in prediction functions for modality classification
- Image loading and error handling in prediction functions
- Argument formatting in Predict_Multi functions for shell-safe token joining
- Retention of empty metric groups when generating wide prediction metrics
- Affine selection in affine checks by prioritizing qform metadata

**Changed:**

- Refactored workflow management for better control of the connections of the modular options
- Better workflow reuse patterns in `generate_main_wf_grab_preproc`
- Improved error handling and output processing in prediction workflow
- Argument parsing for `--preproc_results`, now use `--prev_results`, in addition to `--use_prev_preproc` or `--postproc_only`
- Main brain mask now retains CSF, while a separate no-CSF mask is used to remove false-positive clusters
- Normalized images are stored as scaled int16 data to reduce file size
- Stacked prediction filenames use the `_by_fold` suffix for clarity
- Prediction-script arguments are passed through JSON to avoid command-line length limits
- Prediction runs no longer apply masking before post-processing
- Threshold output dtype now follows the `binarize` setting
- Docker images and recipes updated for PDF reporting, TensorFlow compatibility, and ANTs command validation
- Docker image tagging and registry publishing are configured through the Docker CI workflow
- README documentation for partial and rerun pipeline options

## [v0.5.9] - 2026-06-09

**Added:**

- Workflow code export system for easier debug (using the `--export_code` argument)
- `--inverse_t2` option in `run_shiva` for fully containerized SHiVAi calls
- Additional CLI help usage examples

**Fixed:**

- Cluster filtering/labeling now supports optional brain segmentation volume and outside-voxel ratio handling
- `label_clusters` behavior when brain segmentation volume is not provided
- Input tensor dtype consistency across prediction functions

**Changed:**

- Removed default prediction choice from the CLI
- Restored the ability to force a specific GPU for prediction
- Updated prediction scripts to handle the v4 models
- Updated `binarize_premask` `minVol` threshold to half the average brain volume and clarified threshold parameter description
- Refactored Dockerfile package installation and cleanup steps

## [v0.5.8] - 2026-04-13

**Added:**

- Full Docker support for containerized and mixed approach SHiVAi workflows
- New `.dockerignore` and improved Docker images (main + SynthSeg)

**Fixed:**

- Periventricular voxel handling in deep GM nuclei for WMH analysis
- Affine consistency fixes (`sform`/`qform`) in preprocessing and registration flow
- Container interface/debug fixes for mixed Singularity/Apptainer usage
- Working-directory and argument parsing fixes for Docker execution

**Changed:**

- Default container backend set to `singularity` for retrocompatibility
- Rewired preprocessing to apply affine correction earlier in workflows
- Updated ANTs registration parameters for better support of large voxel sizes
- Lobar segmentation optimization and filename normalization improvements
- Updated READMEs and container recipes for the Docker workflow

## [v0.5.7] - 2026-03-25

**Added:**

- Basal ganglia + thalamus to deep WM for WMH statistics
- Initial transform to ANTs registration using center of mass
- Proper winner-takes-all logic for priority labels
- Batch size parameter to SHiVAi configuration
- Step-by-step README for the mixed approach
- Full mixed approach README

**Fixed:**

- FreeSurfer case handling for priority labels on WMH
- Sink node for workflow graph
- Recipes with new SynthSeg file name

**Changed:**

- Workflow graph is now optional (requires graphviz)

## [v0.5.6a] - 2026-03-09

**Changed:**

- Updated step-by-step README for fs_precomp
- Updated to use fs_precomp in fully contained mode
- Minor README updates
- Updated .sif download link

## [v0.5.6] - 2026-02-25

**Added:**

- T2 inversion support in SHiVAi
- New step-by-step README
- Controllable variable for bad affine threshold

**Fixed:**

- Improved affine correction to better generalize
- Affine correction taking into account dimension flips on any axis
- Debug fixes from Defacer: all possible orientation codes for Conform node, voxel size handling for morphology in threshold

**Changed:**

- Swapped Conform node to simpler CorrectAffine node for 2nd image prior to registration
- Reduced strictness of threshold for bad affine detection
- Updated SynthSeg recipe with new model info

## [v0.5.5] - 2026-01-08

**Fixed:**

- seg_cleaner when island is on the side of the image
- Interpolation in Conform cancelled when no voxel size change is needed
- FOV of FLAIR in dual preprocessing during Conform
- Wide CSV to include empty cells / missing values

**Added:**

- Conversion of label 77 to WM for FreeSurfer and SynthSeg

## [v0.5.4] - 2025-11-12

**Added:**

- Support for SavedModel-type models (folders instead of files) in prediction
- Fix from xu-boyan (GitHub issue) for BIDS support
- Version info in description

**Fixed:**

- Corrected pip call in Apptainer recipe
- Corrected broken link in README

## [v0.5.3] - 2025-06-04

**Added:**

- Voxel tolerance feature
- fs_precomp support in run_shiva
- Default "qc.csv" to SWOMed workflow
- Documentation for fs_precomp in README

**Fixed:**

- Binding for SynthSeg when using dcm2nii
- Minor debugging and refactoring

## [v0.5.2] - 2025-02-10

**Added:**

- FreeSurfer support for input segmentation
- Full Docker support for SynthSeg

**Fixed:**

- Pre-registered FLAIR by adding Resample_from_to node

**Changed:**

- Replaced SVG with PNG for PDF report compatibility inside containers
- Swapped os.path with pathlib.Path

## [v0.5.1] - 2025-02-03

**Added:**

- Support for pre-registered FLAIR images (prereg_flair argument)
- Docker support
- L/R orientation labels on brain image overlays in reports
- Documentation for Docker integration
- Full license text

**Changed:**

- SynthSeg volumes made optional
- Updated Dockerfile with new TensorFlow version
- Moved library requirements to external file (for Docker layers management)

## [v0.5.0] - 2025-01-20

**Changed:**

- **Major update**: now uses Keras 3 models
- Can run on CPU without GPU
- Updated library versions (TensorFlow and Keras)
- Updated predict_multi for Keras 3 models using pathlib.Path

**Fixed:**

- get_clusters_and_filter_image when filter has nothing to do
- Slurm sbatch_args
- CPU vs GPU in SHiVA brainmask node

**Added:**

- Wired SynthSeg QC
- Dummies for SingularityCommandLine

### Improved

- Morphology opening of binary masks for speed

## [v0.4.2] - 2024-11-26

**Added:**

- CPU inference with configurable thread count
- use_cpu option to predict and related methods

**Fixed:**

- bad_affine check for non-isotropic space

**Changed:**

- Each workflow instance runs in a different subject-specific directory
- Removed default values of args; args now override config.yml settings

## [v0.4.1] - 2024-11-05

**Added:**

- Option to run SynthSeg using local install even when containerized
- use_cpu argument to force CPU inference
- New predict_multi script and command line

**Fixed:**

- Realpath used in Singularity for path parsing
- nan_to_num added to intensity normalization
- predict_multi with Singularity

**Changed:**

- Updated container download link
- Set numpy version < 2.0
- License text updates with AGPL logo and acknowledgements
- Updated READMEs with structure corrections and details
- Removed problematic code in Conform interface

## [v0.4.0] - 2024-09-17

**Added:**

- New batch GPU prediction interface (Predict_Multi)
- Docker entrypoint and Dockerfile
- Suffix to output name for resample_from_to interface

**Changed:**

- Updated prediction workflow and main workflow with new prediction interface
- Removed old directories
- Updated download link for container

## [v0.3.13] - 2024-09-04

**Added:**

- SWOMed SynthSeg workflow (first complete version)
- Preprocessing-only mode
- Option to inverse image after intensity normalization
- SWI echo time configuration in config file
- File selector after dcm2nii for SWI (handles 2 generated files)
- All prediction combinations to SHiVAi node

**Fixed:**

- Crop when applying previous cdg
- Circular import issue
- Bug corrections for SWOMed integration

**Changed:**

- Renamed shivautils to shivai
- Improved external capsule segmentation
- Reorganized prep_json for importable function
- Major update for SWOMed: dicom/nifti handling, model descriptor management

## [v0.3.11] - 2024-04-26

**Added:**

- First version of SWOMed SHiVAi workflow
- All outputs to SHiVAi interface
- Conform can now ignore bad affine (e.g. for SHiVA masking)

**Changed:**

- Absent SHiVAi outputs stay undefined
