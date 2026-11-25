#!/usr/bin/env python
import os
import argparse
import yaml
import json
import xml.etree.ElementTree as ET
import pandas as pd
from pathlib import Path
from shivai import __version__


def shivaParser():
    DESCRIPTION = """
SHIVA pipeline for deep-learning imaging biomarkers computation. Performs resampling and coregistration
of a set of structural NIfTI head image, followed by intensity normalization, and cropping centered on the brain.
A nipype workflow is used to preprocess a lot of images at the same time.
The segmentation from the wmh, cmb and pvs models are generated depending on the inputs. A Report is generated.

Input data can be staged in BIDS or a simplified file arborescence, or described with a JSON file (for the 3D Slicer extension).

Shivai version: """ + __version__
    USAGE = """
Usage examples:
\tshiva --in /path/to/input/folder --out /path/to/output/folder --prediction PVS --config /path/to/config.yml
\tshiva --in /path/to/input/folder --out /path/to/output/folder --prediction PVS2 WMH --sub_names sub-001 sub-002 --config /path/to/config.yml --brain_seg synthseg
\tshiva --in /path/to/input/folder --out /path/to/output/folder --prediction all --sub_list /path/to/sub_list.txt --config /path/to/config.yml --replace_t1 t2 --inverse_t2 --containerized_nodes --run_plugin SLURM
    """

    parser = argparse.ArgumentParser(description=DESCRIPTION, epilog=USAGE,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)

    parser.add_argument('--in', dest='in_dir',
                        help='Folder path with files, BIDS structure folder path or JSON formatted extract of the Slicer plugin',
                        metavar='path/to/existing/folder/structure',
                        required=True)

    parser.add_argument('--out', dest='out_dir',
                        type=str,
                        help='Output folder path (nipype working directory)',
                        metavar='path/to/nipype_work_dir',
                        required=True)

    parser.add_argument('--prediction',
                        choices=['PVS', 'PVS2', 'WMH', 'CMB', 'LAC', 'all'],
                        nargs='+',
                        help=("Choice of the type of prediction (i.e. segmentation) you want to compute.\n"
                              "A combination of multiple predictions (separated by a white space) can be given.\n"
                              "- 'PVS' for the segmentation of perivascular spaces using only T1 scans\n"
                              "- 'PVS2' for the segmentation of perivascular spaces using both T1 and FLAIR scans\n"
                              "- 'WMH' for the segmentation of white matter hyperintensities (requires both T1 and FLAIR scans)\n"
                              "- 'CMB' for the segmentation of cerebral microbleeds (requires SWI scans)\n"
                              "- 'LAC' for the segmentation of cerebral lacunas (requires both T1 and FLAIR scans)\n"
                              "- 'all' for doing 'PVS2', 'WMH', 'CMB' and 'LAC' segmentation (requires T1, FLAIR, and SWI scans). "
                              "Using 'all PVS' replace the PVS2 prediction with the PVS prediction (it does not do both PVS2 + PVS prediction)."),
                        required=True)

    parser.add_argument('--input_type',
                        choices=['standard', 'BIDS', 'swomed'],  # , 'json'
                        help="Way to grab and manage nifti files : 'standard' (default) or 'BIDS'",
                        default='standard')

    parser.add_argument('--db_name',
                        help='Name of the data-base the input scans originate from. It is only to add this detail in the report')

    parser.add_argument('--file_type',
                        choices=['nifti', 'dicom'],  # , 'json'
                        help="The type of files input: 'nifti' (default) or 'dicom'",
                        default='nifti')

    sub_lists_args = parser.add_mutually_exclusive_group()
    sub_lists_args.add_argument('--sub_list',
                                type=str,
                                required=False,
                                help=('Text file containing the list of participant IDs to be processed. The IDs must be '
                                      'the same as the ones given in the input folder. In the file, the IDs can be separated '
                                      'by a whitespace, a new line, or any of the following characters [ "," ";" "|" ] '
                                      '(or a combination of those). If none of --sub_list, --sub_names, or --exclusion_list '
                                      'are used, all the participants in the input folder will be processed'))

    sub_lists_args.add_argument('--sub_names',
                                nargs='+',
                                required=False,
                                help=('List of participant IDs to be processed. With this option, the IDs are given directly '
                                      'in the command line, separated by a white-space, and must be the same as the ones given '
                                      'in the input folder. If none of --sub_list, --sub_names, or --exclusion_list '
                                      'are used, all the participants in the input folder will be processed'))

    sub_lists_args.add_argument('--exclusion_list',
                                type=str,
                                required=False,
                                help=('Text file containing the list of participant IDs to NOT be processed. This option can be '
                                      'used when processing all the data in the input folder except for a few (because they have '
                                      'faulty data for exemple).\n'
                                      'In the file, the syntax is the same as for --sub_list\n.'
                                      'If none of --sub_list, --sub_names, or --exclusion_list '
                                      'are used, all the participants in the input folder will be processed'))

    parser.add_argument('--replace_t1',
                        type=str,
                        metavar='img_type',
                        help=('Image type to be used instead of T1w for PVS (and PVS2), WMH, and Lacuna segmentations.\n'
                              '(Note that part of the labels may keep the "t1" notation instead of the image type you '
                              'specified)'))

    parser.add_argument('--inverse_t2',
                        action='store_true',
                        help=('If set, the T2 image intensities will be inverted during preprocessing. Assumes that "replace_t1" is set to a T2-weighted image.'))

    parser.add_argument('--replace_flair',
                        type=str,
                        metavar='img_type',
                        help=('Image type to be used instead of FLAIR for PVS2, WMH, and Lacuna segmentations.\n'
                              '(Note that part of the labels may keep the "flair" notation instead of the image type you '
                              'specified)'))

    parser.add_argument('--replace_swi',
                        type=str,
                        metavar='img_type',
                        help=('Image type to be used instead of SWI for CMB segmentations.\n'
                              '(Note that part of the labels may keep the "swi" notation instead of the image type you '
                              'specified)'))

    parser.add_argument('--use_t1',
                        action='store_true',
                        help=('Can be used when predicting CMBs only (so only expecting SWI acquisitions) while T1 acquisitions '
                              'are available. This enable the CMB preprocessing steps using t1 for the brain parcelization. '
                              'This option can also be used with "replace_t1" to use another type of acquisition.'))

    parser.add_argument('--brain_seg',
                        choices=['shiva', 'shiva_gpu', 'synthseg', 'synthseg_cpu', 'synthseg_precomp', 'fs_precomp', 'premasked', 'custom'],
                        help=('Type of brain segmentation used in the pipeline\n'
                              '- "shiva" uses an inhouse AI model to create a simple brain mask. By default it runs on CPUs.\n'
                              '- "shiva_gpu" is the same as "shiva" but runs on a GPU\n'
                              '- "synthseg" uses the Synthseg, AI-based, parcellation scheme from FreeSurfer to give a full '
                              'parcellation of the brain and adapted region-wise metrics of the segmented biomarkers. It uses '
                              'a GPU by default.\n'
                              '- "synthseg_cpu" is the same as "synthseg" but running on CPUs (which number can be controlled '
                              'with "--ai_threads"), and is thus much slower\n'
                              '- "synthseg_precomp" is used when the synthseg parcellisation was precomputed and is already '
                              'stored in the results (typically used by the run_shiva.py script)\n'
                              '- "premasked" is to be used if the input images are already masked/brain-extracted\n'
                              '- "custom" considers that you provide a custom brain segmentation. If the said segmentation is '
                              'a full brain parcellation for region-wise analysis, a LUT must be provided with the "--custom_LUT"'
                              'argument. Otherwise, the segmentation is considered simply as a brain mask. In any case, the provided segmentation '
                              'must cover the entire brain as it is used to normalize voxel intensities accross the whole brain.\n'
                              '- "fs_precomp" considers that, in the input folder, you provide brain segmentations created by FreeSurfer. '
                              'It can be .nii(.gz) or .mgz files, but the filename must be "aparc+aseg" (e.g. "aparc+aseg.mgz")'),
                        default='shiva')

    parser.add_argument('--ss_qc',
                        action='store_true',
                        help='Runs the SynthSeg QC if --brain_seg synthseg* is selected too.')

    parser.add_argument('--ss_vol',
                        action='store_true',
                        help='Runs the SynthSeg volumes if --brain_seg synthseg* is selected too.')

    parser.add_argument('--ai_threads',
                        default=8,
                        type=int,
                        help=('Number of threads (default is 8) to create for parallel computation when using cpu to compute AI-based parcellation. '
                              'This involve the following options "--brain_seg shiva", "--brain_seg synthseg_cpu", and "--use_cpu".')
                        )

    parser.add_argument('--custom_LUT',
                        type=str,
                        help=('Look-up table (LUT) for the association between values and region name in a custom brain segmentation '
                              '(when using "custom" in "--brain_seg").\n'
                              'If no LUT is provided, the custom segmentation is assumed to be a simple brain mask.\n'
                              'The different accepted LUT styles are:\n'
                              '- .json file with paired brain region names and integer labels (keys and values can be either, but '
                              'stay consistent in the file)\n'
                              '- BIDS style .tsv file\n'
                              '- FSL style .lut file\n'
                              '- FSL style .xml file\n'
                              '- FreeSurfer style .txt file'))

    parser.add_argument('--use_cpu',
                        action='store_true',
                        help='If selected, will ignore available GPU(s) and run the segmentations on CPUs. Be aware that some models may not be compatible with this option.')

    parser.add_argument('--bcg_ratio',
                        default=0.25,
                        type=float,
                        help='Background-to-cluster ratio for filtering clusters (default: 0.25 = if 25 percent of the cluster is background, it will be filtered out)')

    parser.add_argument('--swomed_parc',  # Hidden option overriding 'brain_seg', used in SWOMed to give the path to the synthseg parcelation
                        required=False,
                        help=argparse.SUPPRESS)

    parser.add_argument('--swomed_ssvol',  # Hidden option used in SWOMed to give the path to the synthseg vol.csv file
                        required=False,
                        help=argparse.SUPPRESS)

    parser.add_argument('--swomed_ssqc',  # Hidden option used in SWOMed to give the path to the synthseg qc.csv file
                        required=False,
                        help=argparse.SUPPRESS)

    parser.add_argument('--swomed_t1',  # Hidden option overriding 't1', used in SWOMed to give the path to the t1 (or equivalent)
                        required=False,
                        help=argparse.SUPPRESS)

    parser.add_argument('--swomed_flair',  # Hidden option overriding 'brain_seg', used in SWOMed to give the path to the flair (or equivalent)
                        required=False,
                        help=argparse.SUPPRESS)

    parser.add_argument('--swomed_swi',  # Hidden option overriding 'brain_seg', used in SWOMed to give the path to the swi (or equivalent)
                        required=False,
                        help=argparse.SUPPRESS)

    container_args = parser.add_mutually_exclusive_group()

    container_args.add_argument('--containerized_all',
                                help='Used when the whole process is launched from inside a container',
                                action='store_true')

    container_args.add_argument('--containerized_nodes',
                                help=('Used when the process uses the Apptainer/Singularity or Docker container '
                                      'to run specific nodes (prediction and registration). Set the container type within the yaml config file.'),
                                action='store_true')

    parser.add_argument('--local_synthseg',
                        action='store_true',
                        help='If selected, overrides the --containerized_nodes option for synthseg, using the local installation instead')

    parser.add_argument('--prereg_flair',
                        action='store_true',
                        help='If selected, the FLAIR images are concidered pre-registered to the the T1 images (no additional registration will be done).')

    parser.add_argument('--anonymize',
                        action='store_true',
                        help='Anonymize the report')

    parser.add_argument('--run_plugin',
                        default='Linear',
                        help=('Type of plugin used by Nipype to run the workflow.\n'
                              '(see https://nipype.readthedocs.io/en/0.11.0/users/plugins.html '
                              'for more details ). Default is "Linear" (i.e. sequential execution). '
                              'Can be set to "SLURM" for cluster execution.'))

    parser.add_argument('--run_plugin_args',  # hidden feature: you can also give a json string '{"arg1": val1, ...}'
                        type=str,
                        help=('Configuration file (.yml) for the plugin used by Nipype to run the workflow.\n'
                              'It will be imported as a dictionary and given plugin_args '
                              '(see https://nipype.readthedocs.io/en/0.11.0/users/plugins.html '
                              'for more details )'))

    parser.add_argument('--node_plugin_args',
                        type=str,
                        help=('Configuration file (.yml) for the plugin used by Nipype to run some specific nodes. '
                              'It will be imported as a dictionary of dictionaries. The root keys refer to the nodes '
                              '("pred" and "reg" available now, for the predictions and registration nodes) and the '
                              'dictionary they are referring to are "plugin_args" so they must follow the Nipype '
                              'syntax for this argument (see https://nipype.readthedocs.io/en/0.11.0/users/plugins.html '
                              'for more details )'))

    parser.add_argument('--max_jobs',
                        type=int,
                        default=50,
                        help='Number of jobs to run and queue simultaneously when using an HPC plugin (like SLURM). Default is 50.'
                        )

    parser.add_argument('--prev_qc',
                        type=str,
                        default=None,
                        help=('CSV file from a previous QC with the metrics computed on other participants '
                              'preprocessing. This data will be used to estimate outliers and thus help detect '
                              'participants that may have a faulty preprocessing'))

    sub_workflows = parser.add_mutually_exclusive_group()
    sub_workflows.add_argument('--preproc_only',
                               action='store_true',
                               help=('If used, only the preprocessing steps will be run (usefull for training new data for example).\n'
                                      'This option still needs the "--prediction" argument to know what type of input will be given\n'
                                      'for the preprocessing.'))
    sub_workflows.add_argument('--use_prev_preproc',
                               action='store_true',
                               help=('If selected, the preprocessing steps will be skipped and the data from a previous shiva run will be used. '
                                      'This requires the --prev_results argument to be provided.'))
    sub_workflows.add_argument('--postproc_only',
                               action='store_true',
                               help=('If selected, only the postprocessing steps will be run, using preprocessed data and previous segmentation results. '
                                      'This requires the --prev_results argument to be provided.'))

    parser.add_argument('--prev_results',
                        type=str,
                        help=(
                            'Path to the results folder of a previous shiva run, containing all the preprocessed data.\n'
                            'Requires that all the subjects from the current subject list (as per the content of --in or --sub_list) '
                            'are available in the results folder. If you have subjects with missing preprocessed data, you will '
                            'need to run their processing separatly.'
                        ))

    parser.add_argument('--enable_affine_reset',
                        action='store_true',
                        help=('If selected, the affine correction will be applied to the input images before any other processing. '
                              'This is useful when the input images have a wrong affine matrix (e.g. from a DICOM to NIfTI conversion). '
                              'However, it means the final predictions will not be aligned with the native space (with bad affine)'))

    parser.add_argument('--save_graph',
                        action='store_true',
                        help='If selected, the workflow graph will be saved as a .svg file in the output folder. Requires Graphviz to be installed.')

    parser.add_argument('--export_code',
                        action='store_true',
                        help=('(Experimental) If selected, the workflow code will be exported as a .py file in the output folder. '
                              'As of now, the exported code is not runnable as is, but it will provide a good view of the workflow '
                              'structure and the different nodes used, as well as the parameters given to those nodes. This can be '
                              'useful for debugging and reproducibility purposes.'))

    parser.add_argument('--girder_upload',
                        action='store_true',
                        help=('If selected, the results will also be uploaded to a Girder server, in addition to being saved '
                              'locally. Requires a "girder" section (host, and a "collection" or "root_folder_id", plus '
                              '"subjectwise_folders"/"global_folders" path mappings) in the --config file - see the README\'s '
                              '"Uploading results to Girder" section. The Girder API key/password are never read from the '
                              'command line or the config file: you will be prompted for them interactively, unless they are '
                              'supplied programmatically (when manually calling shivai) or via the SHIVAI_GIRDER_API_KEY / '
                              'SHIVAI_GIRDER_USERNAME / SHIVAI_GIRDER_PASSWORD environment variables (e.g. for automated, '
                              'non-interactive runs).'))

    file_management = parser.add_mutually_exclusive_group()

    file_management.add_argument('--keep_all',
                                 action='store_true',
                                 help='Keep all intermediary file')

    file_management.add_argument('--debug',
                                 action='store_true',
                                 help='Like --keep_all plus stop on first crash. Also automatically set save_graph to True.')

    file_management.add_argument('--remove_intermediates',
                                 action='store_true',
                                 help=('Remove the folder containing all the intermediary steps, keeping only the "results" folder.\n'
                                       'Obvioulsy not compatible with debugging or re-running the workflow.'))

    # Config file where lots of arguments are already written
    parser.add_argument('--config',
                        type=str,
                        help=('Configuration file (.yml) containing the information and parameters for the '
                              'AI model (as well as the path to the AppTainer container when used).\n'
                              'Using a configuration file is incompatible with the arguments listed below '
                              '(i.e. --model --swi_file_num --percentile --threshold --threshold_clusters '
                              '--final_dimensions --voxels_size --voxels_tolerance --brainmask_descriptor --pvs_descriptor '
                              '--pvs2_descriptor --wmh_descriptor --cmb_descriptor, --lac_descriptor).'),
                        default=None)

    # Manual input if no config file
    parser.add_argument('--container_runtime',
                        choices=['apptainer', 'singularity', 'docker'],
                        default=None,
                        help=('Container runtime to use when using containerized nodes. Only used if --containerized_nodes or --containerized_all are selected. '
                              'Default is apptainer/singularity.'))
    parser.add_argument('--container_image',
                        default=None,
                        help='path to the SHiVAI Apptainer image (.sif file) or name of the Docker image (e.g. "shivai:latest")')

    parser.add_argument('--synthseg_image',
                        default=None,
                        help='path to the Synthseg Apptainer image (.sif file) or name of the Docker image (e.g. "synthseg:latest")')

    parser.add_argument('--model',
                        default=None,
                        help='path to the AI model weights and descriptors')

    parser.add_argument('--swi_file_num',
                        type=int,
                        help='Index (starting at 0) of the SWI file to select after DICOM to NIfTI conversion (i.e. which echo to chose)')

    parser.add_argument('--percentile',
                        type=float,
                        # default=99,
                        help='Percentile of the data to keep when doing image normalisation (to remove hotspots)')

    parser.add_argument('--threshold',
                        type=float,
                        # default=0.5,
                        help='Threshold to binarise estimated brain mask')

    parser.add_argument('--threshold_pvs',
                        type=float,
                        # default=0.5,
                        help='Threshold to compute PVS clusters metrics')

    parser.add_argument('--threshold_wmh',
                        type=float,
                        # default=0.2,
                        help='Threshold to compute WMH clusters metrics')

    parser.add_argument('--threshold_cmb',
                        type=float,
                        # default=0.5,
                        help='Threshold to compute CMB clusters metrics')

    parser.add_argument('--threshold_lac',
                        type=float,
                        # default=0.2,
                        help='Threshold to compute lacuna clusters metrics')

    parser.add_argument('--threshold_clusters',
                        type=float,
                        help=('Unique threshold to compute clusters metrics '
                              'for all biomarkers, override biomarker-specific '
                              'thresholds'))

    parser.add_argument('--min_pvs_size',
                        type=int,
                        # default=5,
                        help='Size (in voxels at "voxels_size") below which segmented PVSs are discarded')

    parser.add_argument('--min_wmh_size',
                        type=int,
                        # default=1,
                        help='Size (in voxels at "voxels_size") below which segmented WMHs are discarded')

    parser.add_argument('--min_cmb_size',
                        type=int,
                        # default=1,
                        help='Size (in voxels at "voxels_size") below which segmented CMBs are discarded')

    parser.add_argument('--min_lac_size',
                        type=int,
                        # default=3,
                        help='Size (in voxels at "voxels_size") below which segmented lacunas are discarded')

    parser.add_argument('--final_dimensions',
                        nargs=3, type=int,
                        # default=(160, 214, 176),
                        help='Final image array size in i, j, k.')

    parser.add_argument('--batch_size',
                        type=int,
                        # default=20,
                        help=('Batch size used for predictions, i.e. number of images fed to the GPU at the same time. '
                              'If you get an OOM error, try reducing this number.'))

    parser.add_argument('--voxels_size', nargs=3,
                        type=float,
                        # default=(1.0, 1.0, 1.0),
                        help='Voxel size of final image')

    parser.add_argument('--voxels_tolerance', nargs=3,
                        type=float,
                        # default=(0.0, 0.0, 0.0),
                        help=('Tolerance on the original voxel size: if the difference between the original '
                              'voxel size and the final voxel size (give by voxels_size) is less than the '
                              'tolerance, then the original voxel size is kept.'))

    parser.add_argument('--aff_correc_thr',
                        type=float,
                        # default=0.005,
                        help=('Threshold used to detect faulty affine in image header (between 0 and 1), '
                              'triggering a reset to identity and thus keeping the original '
                              'image orientation and dimensions. Lower values = stricter condition'))

    parser.add_argument('--interpolation',
                        type=str,
                        # default='WelchWindowedSinc',
                        help='Interpolation applied by ANTs during registration (deprecated, use the "ants" field in the configuration file)')

    parser.add_argument('--brainmask_descriptor',
                        type=str,
                        # default='brainmask/V0/model_info.json',
                        help='brainmask descriptor file path')

    parser.add_argument('--pvs_descriptor',
                        type=str,
                        # default='T1-PVS/V1/model_info.json',
                        help='pvs descriptor file path')

    parser.add_argument('--pvs2_descriptor',
                        type=str,
                        # default='T1.FLAIR-PVS/V0/model_info.json',
                        help='pvs dual descriptor file path')

    parser.add_argument('--wmh_descriptor',
                        type=str,
                        # default='T1.FLAIR-WMH/V1/model_info.json',
                        help='wmh descriptor file path')

    parser.add_argument('--cmb_descriptor',
                        type=str,
                        # default='SWI-CMB/V1/model_info.json',
                        help='cmb descriptor file path')

    parser.add_argument('--lac_descriptor',
                        type=str,
                        # default='T1.FLAIR-LAC/model_info.json',
                        help='Lacuna descriptor file path')
    
    parser.add_argument('--version', action='version', version=__version__)

    return parser


def parse_LUT(inLUT):  # TODO: tester avec de vraies LUT
    '''
    Parse the input LUT file into a dict
    '''
    # when inLUT is a json file
    if os.path.splitext(inLUT)[-1] == '.json':
        with open(inLUT, 'r') as jsonLUT:
            dictLUT = json.load(jsonLUT)
        if all(isinstance(k, str) for k in dictLUT) and all(isinstance(val, int) for val in dictLUT.values()):
            pass  # All is well and good
        elif all(isinstance(k, int) for k in dictLUT) and all(isinstance(val, str) for val in dictLUT.values()):
            # keys and values must be swapped
            dictLUT = {val: k for k, val in dictLUT.items()}
        else:
            raise ValueError('Unrecognized key:value structure in the LUT. One must be str and the other int')

    # when inLUT is a tsv file (see )
    if os.path.splitext(inLUT)[-1] == '.tsv':
        dictLUT = {}
        dfLUT = pd.read_csv(inLUT, sep='\t+', engine='python')
        if 'abbreviation' in dfLUT:
            regcol = 'abbreviation'
        else:
            regcol = 'name'
        for _, row in dfLUT.iterrows():
            reg = row[regcol]
            val = int(row['index'])
            dictLUT[reg] = val

    # when inLUT is a FSL style .lut LUT
    if os.path.splitext(inLUT)[-1] == '.lut':
        dictLUT = {}
        with open(inLUT, 'r') as lutLUT:
            for line in lutLUT.readlines():
                line = line.strip()
                line = line.split(' ')
                line = [val for val in line if val != '']  # filtering out additional whitespace spots
                if line:
                    if line[0].isdigit():
                        val = int(line[0])
                        reg = ' '.join(line[4:])  # Region name can have spaces and starts in 5th position (after label and RGB)
                        dictLUT[reg] = val

    # when inLUT is a FSL style .xml LUT
    if os.path.splitext(inLUT)[-1] == '.xml':
        dictLUT = {}
        # import xml.etree.ElementTree as ET
        tree = ET.parse(inLUT)
        root = tree.getroot()
        for label in root.iter('label'):
            val = int(label.get('index'))
            reg = label.text
            dictLUT[reg] = val

    # when inLUT is a FreeSurfer style .txt LUT (e.g. https://surfer.nmr.mgh.harvard.edu/fswiki/FsTutorial/AnatomicalROI/FreeSurferColorLUT)
    if os.path.splitext(inLUT)[-1] == '.txt':
        dictLUT = {}
        with open(inLUT, 'r') as lutLUT:
            for line in lutLUT.readlines():
                line = line.strip()
                line = line.split(' ')
                line = [val for val in line if val != '']
                if line:
                    if line[0].isdigit():
                        val = int(line[0])
                        reg = line[1]
                        dictLUT[reg] = val

    return dictLUT


def set_args_and_check(inParser):

    args = inParser.parse_args()
    if args.prev_results is not None and not (args.use_prev_preproc or args.postproc_only):
        inParser.error('"--prev_results" requires either "--use_prev_preproc" or "--postproc_only".')
    args.in_dir = os.path.abspath(args.in_dir)
    args.out_dir = os.path.abspath(args.out_dir)

    if args.debug:
        args.keep_all = True
        args.save_graph = True

    # Check if there is a LUT with the custom seg and parse it
    if args.brain_seg == 'custom' and args.custom_LUT:
        args.custom_LUT = os.path.abspath(args.custom_LUT)
        if not os.path.exists(args.custom_LUT):
            raise inParser.error(f'Using the "custom" segmentation with a LUT but the file given with '
                                 f'--custom_LUT was not found: {args.custom_LUT}')
        args.custom_LUT = parse_LUT(args.custom_LUT)

    if args.file_type == 'dicom' and args.input_type == 'BIDS':
        raise inParser.error('BIDS data structure not compatible with DICOM input')

    args = parse_sub_list(inParser, args)

    # Check the SWOMed direct input paths
    if args.swomed_parc is not None and not os.path.exists(args.swomed_parc):
        inParser.error(f'The parcellation given to "--swomed_parc" was not found: {args.swomed_parc}')
    if args.swomed_t1 is not None and not os.path.exists(args.swomed_t1):
        inParser.error(f'The t1 given to "--swomed_t1" was not found: {args.swomed_t1}')
    if args.swomed_flair is not None and not os.path.exists(args.swomed_flair):
        inParser.error(f'The flair given to "--swomed_flair" was not found: {args.swomed_flair}')
    if args.swomed_swi is not None and not os.path.exists(args.swomed_swi):
        inParser.error(f'The swi given to "--swomed_swi" was not found: {args.swomed_swi}')

    # Parse the thresholds
    if args.threshold_clusters is not None:
        if args.config:
            raise inParser.error('Both "--threshold_clusters" and "--config" were given as argument, '
                                 'but only one of them can be used at the same time.')
        # threshold_clusters override the others
        args.threshold_pvs = args.threshold_clusters
        args.threshold_wmh = args.threshold_clusters
        args.threshold_cmb = args.threshold_clusters
        args.threshold_lac = args.threshold_clusters

    # Check if inverse_t2 is used properly
    if args.inverse_t2 and (args.replace_t1 is None):
        inParser.error('The "--inverse_t2" option can only be used when "--replace_t1" is set.')

    # Girder upload settings (non-secret only - the API key/password are never read from the config file)
    args.girder_host = None
    args.girder_auth_method = 'api_key'
    args.girder_collection = None
    args.girder_root_folder_id = None
    args.girder_subjectwise_folders = {}
    args.girder_global_folders = {}
    args.girder_overwrite = False
    args.girder_create_missing_folders = True
    args.girder_verify_ssl = True

    # Parse the config file
    if args.config:
        config_params = {
            'percentile': 99.0, 
            'threshold': 0.5, 
            'threshold_pvs': 0.5, 
            'threshold_wmh': 0.2,
            'threshold_cmb': 0.5, 
            'threshold_lac': 0.2, 
            'min_pvs_size': 5, 
            'min_wmh_size': 1,
            'min_cmb_size': 1, 
            'min_lac_size': 3,
            'final_dimensions': [160, 214, 176],
            'batch_size': 20,
            'voxels_size': [1.0, 1.0, 1.0],
            'voxels_tolerance': [0.0, 0.0, 0.0],
            'aff_correc_thr': 0.005
        }
        args.config = os.path.abspath(args.config)
        with open(args.config, 'r') as file:
            yaml_content = yaml.safe_load(file)
        print(yaml_content)

        if args.containerized_all or args.containerized_nodes:
            if args.container_runtime is None:
                if 'container_runtime' not in yaml_content:
                    args.container_runtime = 'singularity'  # default to singularity if not specified anywhere
                else:
                    args.container_runtime = yaml_content.get('container_runtime')

            if args.container_runtime in ['apptainer', 'singularity']:
                if args.container_image is None:
                    args.container_image = yaml_content.get('apptainer_image')
                if 'synthseg' in args.brain_seg and not args.brain_seg == 'synthseg_precomp' and args.synthseg_image is None:
                    args.synthseg_image = yaml_content.get('synthseg_image')
            elif args.container_runtime == 'docker':
                if args.container_image is None:
                    args.container_image = yaml_content.get('docker_image')
                if 'synthseg' in args.brain_seg and not args.brain_seg == 'synthseg_precomp' and args.synthseg_image is None:
                    args.synthseg_image = yaml_content.get('synthseg_docker_image')
        print(f'Container runtime set to: {args.container_runtime}')
        print(f'Container image set to: {args.container_image}')
        print(f'SynthSeg image set to: {args.synthseg_image}')

        girder_cfg = yaml_content.get('girder', {}) or {}
        args.girder_host = girder_cfg.get('host')
        args.girder_auth_method = girder_cfg.get('auth_method', 'api_key')
        args.girder_collection = girder_cfg.get('collection')
        args.girder_root_folder_id = girder_cfg.get('root_folder_id')
        args.girder_subjectwise_folders = girder_cfg.get('subjectwise_folders', {}) or {}
        args.girder_global_folders = girder_cfg.get('global_folders', {}) or {}
        args.girder_overwrite = girder_cfg.get('overwrite', False)
        args.girder_create_missing_folders = girder_cfg.get('create_missing_folders', True)
        args.girder_verify_ssl = girder_cfg.get('verify_ssl', True)

        parameters = yaml_content['parameters']
        for param, default_value in config_params.items():
            if getattr(args, param) is None:  # Giving param as argument to the command line overrides the config.yml params
                setattr(args, param, parameters.get(param, default_value))
        if args.model is None and 'model_path' in yaml_content.keys():
            args.model = yaml_content['model_path']  # only used when not with container, otherwise set to '/mnt/model' (see below)

        args.ants = {}
        if len(parameters.get('ants', {})) > 0:
            args.ants = parameters['ants']
        
        default_ants = {
            'mask_fixed_image': True,
            'interpolation': 'WelchWindowedSinc',
            'metric': ['MI'],
            'radius_or_number_of_bins': [32],
            'smoothing_sigmas': [[4, 2, 1, 0]],
            'sigma_units': ['mm'],
            'shrink_factors': [[4, 2, 1, 1]],
            'number_of_iterations': [[1000, 500, 250, 125]],
            'sampling_strategy': ['Regular'],
            'sampling_percentage': [0.25],
            'winsorize_lower_quantile': 0.005,
            'winsorize_upper_quantile': 0.995,
            'initial_moving_transform_com': None
        }
            
        if args.interpolation is not None and len(args.ants) == 0:
            default_ants['interpolation'] = args.interpolation
        
        # Merge default_ants with args.ants, giving precedence to args.ants
        args.ants = {**default_ants, **args.ants}

        # Checking and setting the model descriptors (not checking md5 yet though)
        if args.brainmask_descriptor is None:  # otherwise override the config file when manually inputing the descriptor file
            if 'brainmask_descriptor' in parameters:
                args.brainmask_descriptor = parameters['brainmask_descriptor']
            elif 'shiva' in args.brain_seg:
                inParser.error('The model descriptor (json file) for the shiva brain masking model has not been specified')
        if args.pvs_descriptor is None:
            if 'PVS_descriptor' in parameters:
                args.pvs_descriptor = parameters['PVS_descriptor']
            elif 'PVS' in args.prediction:
                inParser.error('The model descriptor (json file) for the monomodal PVS model has not been specified')
        if args.pvs2_descriptor is None:
            if 'PVS2_descriptor' in parameters:
                args.pvs2_descriptor = parameters['PVS2_descriptor']
            elif 'PVS2' in args.prediction or ('all' in args.prediction and 'PVS' not in args.prediction):
                inParser.error('The model descriptor (json file) for the bimodal PVS model has not been specified')
        if args.wmh_descriptor is None:
            if 'WMH_descriptor' in parameters:
                args.wmh_descriptor = parameters['WMH_descriptor']
            elif 'WMH' in args.prediction or 'all' in args.prediction:
                inParser.error('The model descriptor (json file) for the WMH model has not been specified')
        if args.cmb_descriptor is None:
            if 'CMB_descriptor' in parameters:
                args.cmb_descriptor = parameters['CMB_descriptor']
            elif 'CMB' in args.prediction or 'all' in args.prediction:
                inParser.error('The model descriptor (json file) for the CMB model has not been specified')
        if args.lac_descriptor is None:
            if 'LAC_descriptor' in parameters:
                args.lac_descriptor = parameters['LAC_descriptor']
            elif 'LAC' in args.prediction or 'all' in args.prediction:
                inParser.error('The model descriptor (json file) for the Lacuna model has not been specified')
        if ('CMB' in args.prediction or 'all' in args.prediction) and args.file_type == 'dicom':
            if args.swi_file_num is None:
                if 'swi_echo' in parameters:
                    args.swi_file_num = parameters['swi_echo']
                else:
                    inParser.error('No SWI echo number specified for the CMB model with DICOM input')

    args.model = os.path.abspath(args.model)

    # Check containerizing options
    if (args.containerized_all or args.containerized_nodes) and not args.container_image:
        inParser.error(
            'Using a container (with the "--containerized_all" or "containerized_nodes" arguments) '
            'requires a container image (.sif file or docker image name) but none was given. Add its path --container_image '
            'or in the configuration file (.yaml file).')
    if args.containerized_nodes and args.brain_seg in ['synthseg', 'synthseg_cpu'] and not args.synthseg_image:
        inParser.error(
            'Using the "containerized_nodes" option with synthseg, but no synthseg apptainer or docker image was provided')

    if args.brain_seg == 'synthseg_precomp':
        args.synthseg_image = args.container_image  # This is just a dummy here to avoid problems

    # Parse the plugin arguments
    if args.run_plugin_args:
        args.run_plugin_args = parse_plugin_args(args.run_plugin_args)
    else:
        args.run_plugin_args = {}
    args.run_plugin_args['max_jobs'] = args.max_jobs

    if args.node_plugin_args:
        with open(args.node_plugin_args, 'r') as file:
            yaml_content = yaml.safe_load(file)
        args.node_plugin_args = yaml_content
    else:
        args.node_plugin_args = {}

    if args.containerized_all:
        args.model = '/mnt/model'

    # Parse the prediction
    if 'all' in args.prediction:
        if 'PVS' in args.prediction:
            args.prediction = ['PVS', 'WMH', 'CMB', 'LAC']
        else:
            args.prediction = ['PVS2', 'WMH', 'CMB', 'LAC']
    if not isinstance(args.prediction, list):  # When only one input
        args.prediction = [args.prediction]

    # Check the preprocessing files input when given
    if args.prev_results is not None:
        args.prev_results = os.path.abspath(args.prev_results)
        if not os.path.exists(args.prev_results):
            raise ValueError(
                f'The folder containing the results from the previous processing was not found: {args.prev_results}'
            )

        if 'shiva_preproc' not in os.listdir(args.prev_results):
            # We expect the shiva_preproc folder to always be in the results folder, it's kind of a defining trait
            # Searching in all the subfolders of the 'shiva_preproc'
            found = False
            for root, dirs, files in os.walk(args.prev_results):
                if 'shiva_preproc' in dirs:
                    args.prev_results = root
                    found = True
                    break
            if not found:
                raise ValueError(
                    'The folder containing the results  from the previous processing should contain the "shiva_preproc" '
                    f'folder or the folder containing the "shiva_preproc" folder, but it is not the case: {args.prev_results}'
                )
    if args.use_prev_preproc and not args.prev_results:
        raise ValueError(
            'The "--use_prev_preproc" option was selected but the "--prev_results" argument was not given. '
            'Please provide the path to the results folder of a previous shiva run, containing all the preprocessed data.'
        )
    if args.postproc_only and not args.prev_results:
        raise ValueError(
            'The "--postproc_only" option was selected but the "--prev_results" argument was not given. '
            'Please provide the path to the results folder of a previous shiva run, containing all the preprocessed data.'
        )

    if args.girder_upload:
        if args.girder_auth_method not in ('api_key', 'password'):
            inParser.error(
                f'Unknown "girder.auth_method" value "{args.girder_auth_method}" in the config file, '
                'expected "api_key" or "password".'
            )
        if not args.girder_host:
            inParser.error('"--girder_upload" requires a "girder" section with "host" in the --config file.')
        if not args.girder_collection and not args.girder_root_folder_id:
            inParser.error(
                '"--girder_upload" requires either "collection" or "root_folder_id" to be set '
                'in the "girder" section of the --config file.'
            )
        if not args.girder_subjectwise_folders and not args.girder_global_folders:
            inParser.error(
                '"--girder_upload" requires at least one of "subjectwise_folders"/"global_folders" '
                'to be set in the "girder" section of the --config file.'
            )

    return args


def parse_sub_list_file(filename):
    list_path = os.path.abspath(filename)
    sub_list = []
    sep_chars = [' ', ';', '|']
    if not os.path.exists(list_path):
        raise ValueError(f'The participant list file was not found at the given location: {list_path}')
    with open(list_path) as f:
        lines = f.readlines()
    for line in lines:
        line_s = line.strip('\n')
        # replacing potential separators with commas
        for sep in sep_chars:
            if sep in line_s:
                line_s = line_s.replace(sep, ',')
        subs = line_s.split(',')
        sub_list += [s.strip() for s in subs if s]
    return sub_list


def parse_sub_list(inParser, args):

    if not hasattr(args, 'input_type'):  # in case parse_sub_list is called for another parser
        args.input_type = 'standard'
    subject_list = os.listdir(args.in_dir)
    if args.input_type == 'BIDS':
        subject_list = sorted(
            sub for sub in subject_list
            if sub.startswith('sub-') and (Path(args.in_dir) / sub).is_dir()
        )
    if args.sub_list is None and args.sub_names is None:
        if args.exclusion_list:
            args.exclusion_list = parse_sub_list_file(args.exclusion_list)
            subject_list = sorted(list(set(subject_list) - set(args.exclusion_list)))
        args.sub_list = subject_list
    else:
        if args.sub_list:
            args.sub_list = parse_sub_list_file(args.sub_list)
        elif args.sub_names:
            args.sub_list = args.sub_names
        sub_list_no_sess = [sub.split('/')[0] for sub in args.sub_list]  # in case there is a session depth, we check the subject IDs without the session part
        subs_not_in_dir = set(sub_list_no_sess) - set(subject_list)
        if len(subs_not_in_dir) == len(args.sub_list):
            raise inParser.error('None of the participant IDs given in the sub_list file was found in the input directory.\n'
                                 f'Participant IDs given: {args.sub_list}\n'
                                 f'Participant available: {subject_list}')
        elif len(subs_not_in_dir) > 0:
            raise inParser.error(f'Some participants where not found in the input directory: {sorted(list(subs_not_in_dir))}')

    # Checks and parsing of subjects, detetion of potential "session" depth
    has_session = False
    if args.input_type != 'swomed':
        if not args.sub_list:
            inParser.error('No participants were selected in the input directory. Please check the input directory and participant filters.')
        if args.input_type == 'BIDS':
            expected_folders = ['anat']
        elif args.input_type == 'standard':
            expected_folders = ['t1', 'flair', 'swi', 'seg', 't2', 't2s']
        first_subject = args.sub_list[0]
        if '/' in first_subject:
            has_session = True
        else:
            first_subject_path = Path(args.in_dir) / first_subject
            # Find the deepest expected folders and check their depth
            # We should have sub_dir/expected_folder or subdir/session_dir/expected_folder
            dir_found = None
            for expected_folder in expected_folders:
                dir_found = [*first_subject_path.glob(f'{expected_folder}'),
                             *first_subject_path.glob(f'*/{expected_folder}')]
                dir_found = [d for d in dir_found if d.is_dir()]
                if dir_found:
                    break
            if not dir_found:
                raise inParser.error(f'None of the expected folders were found in the input directory. Expected folders are: {expected_folders}.\n'
                                     f'Please check the input directory structure and the "--input_type" argument.\n'
                                     f'Example of expected structure for "standard" input type: sub-01/t1, sub-01/flair, sub-01/swi, etc.\n'
                                     f'Example of expected structure for "BIDS" input type: sub-01/anat/sub-01_T1w.nii.gz, sub-01/anat/sub-01_FLAIR.nii.gz, etc.')
            dir_found = dir_found[0]
            rel_parts = dir_found.relative_to(first_subject_path).parts
            if len(rel_parts) == 2:
                has_session = True
                print(f'Input directory has a session depth: {rel_parts[0]} is considered as a session folder.')
            elif len(rel_parts) == 1:
                print('Input directory does not have a session depth.')
            else:
                raise inParser.error(f'The expected folders were found at a depth superior to 2 folders inside the subject folder, which is not expected. Please check the input directory structure and the "--input_type" argument.\n'
                                     f'Example of expected structure for "standard" input type: sub-01/t1, sub-01/flair, sub-01/swi, etc.\n'
                                     f'Example of expected structure for "BIDS" input type: sub-01/anat/sub-01_T1w.nii.gz, sub-01/anat/sub-01_FLAIR.nii.gz, etc.')

    # Replacing sub_list by the combination of subject name and session name if there is a session depth
    if has_session:
        new_sub_list = []
        for sub in args.sub_list:
            if '/' in sub:
                new_sub_list.append(sub)
                continue
            sub_path = Path(args.in_dir) / sub
            # Find all the session folders based on wether they contain "expected_folders"
            session_dirs = [d for d in sub_path.iterdir() if d.is_dir() and any((d / expected_folder).exists() for expected_folder in expected_folders)]
            if not session_dirs:
                raise inParser.error(f'No session folder was found for subject {sub} while a session depth was detected in the input directory. Please check the input directory structure and the "--input_type" argument.\n'
                                     f'Example of expected structure for "standard" input type: sub-01/t1, sub-01/flair, sub-01/swi, etc.\n'
                                     f'Example of expected structure for "BIDS" input type: sub-01/anat/sub-01_T1w.nii.gz, sub-01/anat/sub-01_FLAIR.nii.gz, etc.')
            for session_dir in session_dirs:
                new_sub_list.append(f'{sub}/{session_dir.name}')
        new_sub_list = sorted(set(new_sub_list))  # just in case
        args.sub_list = new_sub_list

    # Re-applying potential subject selection / filters
    if args.exclusion_list and has_session:  # check for exclusion containing the session
        args.sub_list = sorted(list(set(args.sub_list) - set(args.exclusion_list)))
    return args


def parse_plugin_args(plugin_args_str):
    if os.path.isfile(plugin_args_str):
        with open(plugin_args_str, 'r') as file:
            yaml_content = yaml.safe_load(file)
        plugin_args_str = yaml_content
    else:
        try:
            plugin_args_str = json.loads(plugin_args_str)
        except json.JSONDecodeError:
            raise ValueError('The "--run_plugin_args" argument was not recognised as a file path (file not existing) '
                             f'nor a json string (bad formatting possibly). Input string: {plugin_args_str}')
    return plugin_args_str
