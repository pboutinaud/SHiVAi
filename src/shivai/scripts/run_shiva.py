#!/usr/bin/env python
import subprocess
import argparse
from pathlib import Path
import yaml
import json
import os
import os.path as op
import shlex


def singParser():
    DESCRIPTION = """SHIVA preprocessing for deep learning predictors. Perform resampling of a structural NIfTI head image,
                    followed by intensity normalization, and cropping centered on the brain. A nipype workflow is used to
                    preprocess a lot of images at the same time."""

    parser = argparse.ArgumentParser(description=DESCRIPTION)

    parser.add_argument("-i", "--in", dest='in_dir',
                        type=Path, action='store',
                        help="path of folder images data",
                        required=True)

    parser.add_argument("-o", "--out", dest='out_dir',
                        type=Path, action='store',
                        help="path for output of processing",
                        required=True)

    parser.add_argument("-it", "--input_type",
                        default='standard',
                        choices=['standard', 'BIDS'],  # , 'json'
                        help="File staging convention: 'standard' or 'BIDS'")

    parser.add_argument("-db", "--db_name",
                        help='Name of the data-base the input scans originate from. It is only to add this detail in the report')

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

    parser.add_argument("-c", "--config",
                        help='yaml file for configuration of workflow',
                        required=True)

    parser.add_argument("-p", '--prediction',
                        choices=['PVS', 'PVS2', 'WMH', 'CMB', 'LAC', 'all'],
                        nargs='+',
                        help=("Choice of the type of prediction (i.e. segmentation) you want to compute.\n"
                              "A combination of multiple predictions (separated by a white space) can be given.\n"
                              "- 'PVS' for the segmentation of perivascular spaces using only T1 scans\n"
                              "- 'PVS2' for the segmentation of perivascular spaces using both T1 and FLAIR scans\n"
                              "- 'WMH' for the segmentation of white matter hyperintensities (requires both T1 and FLAIR scans)\n"
                              "- 'CMB' for the segmentation of cerebral microbleeds (requires SWI scans)\n"
                              "- 'LAC' for the segmentation of lacunas (requires both T1 and FLAIR scans)\n"
                              "- 'all' for doing 'PVS2', 'WMH', 'LAC', and 'CMB' segmentation (requires T1, FLAIR, and SWI scans)"),
                        default=['PVS'])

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

    parser.add_argument('--inverse_t2',
                        action='store_true',
                        help=('If set, the T2 image intensities will be inverted during preprocessing. Assumes that "replace_t1" is set to a T2-weighted image.'))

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
                              'argument. Otherwise, the segmentation is considered simply as a brain mask.\n'
                              '- "fs_precomp" considers that, in the input folder, you provide brain segmentations created by FreeSurfer. '
                              'It can be .nii(.gz) or .mgz files, but the filename must be "aparc+aseg" (e.g. "aparc+aseg.mgz")'),
                        default='shiva')

    parser.add_argument('--ss_qc',
                        action='store_true',
                        help='Runs the SynthSeg QC if --brain_seg synthseg* is selected too.')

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
                        help='If selected, will ignore available GPU(s) and run the segmentations on CPUs')

    parser.add_argument('--container_runtime',
                        choices=['apptainer', 'singularity', 'docker'],
                        default=None,
                        help=('Container runtime to use for running SHiVAi. '
                              'If not set, the value from the config file (container_runtime key) is used, '
                              'defaulting to "apptainer".\n'
                              '- "apptainer": use the Apptainer runtime (recommended)\n'
                              '- "singularity": use the Singularity runtime\n'
                              '- "docker": use Docker (requires root or docker group membership)'))

    parser.add_argument('--run_plugin',
                        default='Linear',
                        help=('Type of plugin used by Nipype to run the workflow.\n'
                              '(see https://nipype.readthedocs.io/en/0.11.0/users/plugins.html '
                              'for more details )'))

    parser.add_argument('--run_plugin_args',  # hidden feature: you can also give a json string '{"arg1": val1, ...}'
                        type=str,
                        help=('Configuration file (.yml) for the plugin used by Nipype to run the workflow.\n'
                              'It will be imported as a dictionary and given plugin_args '
                              '(see https://nipype.readthedocs.io/en/0.11.0/users/plugins.html '
                              'for more details )'))

    parser.add_argument('--anonymize',
                        action='store_true',
                        help='Anonymize the report (removes mentions of the participants ID)')

    file_management = parser.add_mutually_exclusive_group()

    file_management.add_argument('--keep_all',
                                 action='store_true',
                                 help='Keep all intermediary file')

    file_management.add_argument('--debug',
                                 action='store_true',
                                 help='Like --keep_all plus stop on first crash')

    file_management.add_argument('--remove_intermediates',
                                 action='store_true',
                                 help=('Remove the folder containing all the intermediary steps, keeping only the "results" folder.\n'
                                       'Obvioulsy not compatible with debugging or re-running the workflow.'))

    # parser.add_argument('--cpus',
    #                     default=10,
    #                     type=float,
    #                     help="Number of CPUs (can be fractions of CPUs) that the Apptainer image will use at most.")
    return parser


def build_exec_command(runtime, image, mounts, gpu, inner_cmd_parts, out_dir=None):
    """Build the container exec command string for the given runtime.

    Parameters
    ----------
    runtime : str
        Container runtime: 'apptainer', 'singularity', or 'docker'.
    image : str
        Container image path (.sif) for apptainer/singularity, or image name:tag for docker.
    mounts : list of str
        Mount specifications as 'src:dest:mode' strings.
    gpu : bool
        Whether to enable GPU support.
    inner_cmd_parts : list of str
        Command and arguments to run inside the container.
    out_dir : str or Path, optional
        Host output directory (unused for Docker; the container working
        directory is always set to /mnt/data/output).

    Returns
    -------
    str
        Complete shell command string.
    """
    inner_cmd = ' '.join(part for part in inner_cmd_parts if part)
    if runtime == 'docker':
        gpu_flag = '--gpus all' if gpu else ''
        volume_flags = ' '.join(f'-v {m}' for m in mounts)
        user_flag = f'--user {os.getuid()}:{os.getgid()}'
        # Pass USER and HOME env vars so getpass.getuser() works without
        # /etc/passwd entry, and nipype can chdir to HOME.
        # Use the container-side mount path, not the host path.
        user_env = f'-e USER={os.getenv("USER", "user")} -e HOME=/mnt/data/output'
        parts = ['docker run --rm', user_flag, user_env, '-w /mnt/data/output', gpu_flag, volume_flags, image, inner_cmd]
    else:
        gpu_flag = '--nv' if gpu else ''
        bind_str = ','.join(mounts)
        parts = [f'{runtime} exec', gpu_flag, '--bind', bind_str, image, inner_cmd]
    return ' '.join(part for part in parts if part)


def main():
    parser = singParser()
    args = parser.parse_args()
    if args.prev_results is not None and not (args.use_prev_preproc or args.postproc_only):
        parser.error('"--prev_results" requires either "--use_prev_preproc" or "--postproc_only".')

    with open(args.config, 'r') as file:
        yaml_content = yaml.safe_load(file)

    # Resolve container runtime
    if args.container_runtime is None:
        args.container_runtime = yaml_content.get('container_runtime', 'apptainer')

    # Select container images based on runtime
    if args.container_runtime in ['apptainer', 'singularity']:
        container_image = yaml_content['apptainer_image']
        container_image_ss = yaml_content.get('synthseg_image')
    else:  # docker
        container_image = yaml_content['docker_image']
        container_image_ss = yaml_content.get('synthseg_docker_image', yaml_content.get('synthseg_image'))

    # Minimal input
    input_ = "--in /mnt/data/input"
    output = "--out /mnt/data/output"
    pred = f"--prediction {' '.join(args.prediction)}"
    config = f"--config /mnt/config/{op.basename(args.config)}"  # Only for Shiva

    if not (op.exists(args.out_dir) and op.isdir(args.out_dir)):
        os.makedirs(args.out_dir)

    # Convert the run_plugin_args yaml file to a json string to avoid mounting too many folders
    if args.run_plugin_args:
        if os.path.isfile(args.run_plugin_args):
            with open(args.run_plugin_args, 'r') as file:
                json_str = json.dumps(yaml.safe_load(file))
                args.run_plugin_args = json_str

    # Optional inputs (common Shiva and Synthseg)
    opt_args1_names = ['replace_t1',
                       'replace_swi',
                       'input_type',
                       'run_plugin',
                       'run_plugin_args']
    opt_args1_bool_names = ['use_t1',
                            'inverse_t2',
                            'keep_all',
                            'debug',
                            'remove_intermediates',
                            'ss_qc']

    opt_args1 = [
        f'--{arg_name} {shlex.quote(str(getattr(args, arg_name)))}'
        for arg_name in opt_args1_names if getattr(args, arg_name)
    ]
    opt_args1 += [f'--{arg_name}' for arg_name in opt_args1_bool_names if getattr(args, arg_name)]

    bind_sublist = None
    if args.sub_list:
        bind_sublist = f"{op.dirname(op.abspath(args.sub_list))}:/mnt/sublist:rw"
        opt_args1.append(f"--sub_list /mnt/sublist/{op.basename(args.sub_list)}")
    elif args.exclusion_list:
        bind_sublist = f"{op.dirname(op.abspath(args.exclusion_list))}:/mnt/sublist:rw"
        opt_args1.append(f"--exclusion_list /mnt/sublist/{op.basename(args.exclusion_list)}")
    elif args.sub_names:
        opt_args1.append(f"--sub_names {' '.join(args.sub_names)}")

    # Synthseg precomputation
    if 'synthseg' in args.brain_seg and not args.prev_results:
        args_ss = []
        gpu_ss = True
        if args.brain_seg == 'synthseg_cpu':
            args_ss.append("--synthseg_cpu")
            args_ss.append(f"--threads {args.ai_threads}")
            gpu_ss = False
        bind_list_ss = [f"{args.in_dir}:/mnt/data/input:rw", f"{args.out_dir}:/mnt/data/output:rw"]
        if bind_sublist:
            bind_list_ss.append(bind_sublist)
        command_ss = build_exec_command(
            args.container_runtime,
            container_image_ss,
            bind_list_ss,
            gpu_ss,
            ["precomp_synthseg.py", input_, output, pred] + args_ss + opt_args1,
            args.out_dir
        )
        print(command_ss)
        res_proc = subprocess.run(command_ss, shell=True)
        if res_proc.returncode != 0:
            raise RuntimeError('The Synthseg process failed. Interrupting the Shiva process.')

    bind_model = f"{yaml_content['model_path']}:/mnt/model:ro"
    bind_input = f"{args.in_dir}:/mnt/data/input:rw"
    bind_output = f"{args.out_dir}:/mnt/data/output:rw"
    bind_config = f"{op.dirname(op.abspath(args.config))}:/mnt/config:rw"

    # Optional input only for Shiva
    opt_args2_names = ['db_name',
                       'replace_flair',
                       'ai_threads']
    opt_args2 = [
        f'--{arg_name} {shlex.quote(str(getattr(args, arg_name)))}'
        for arg_name in opt_args2_names if getattr(args, arg_name)
    ]
    if args.preproc_only:
        opt_args2.append('--preproc_only')
    if args.use_cpu:
        opt_args2.append('--use_cpu')
    if args.use_prev_preproc:
        opt_args2.append('--use_prev_preproc')
    if args.postproc_only:
        opt_args2.append('--postproc_only')

    preproc = None
    if args.prev_results:
        if str(args.out_dir) in args.prev_results:
            path_end = os.path.relpath(args.prev_results, args.out_dir)
            mounted_path = os.path.join('/mnt/data/output', path_end)
            opt_args2.append(f"--prev_results {mounted_path}")
        else:
            preproc = f"{args.prev_results}:/mnt/preproc:rw"
            opt_args2.append("--prev_results /mnt/preproc")

    bind_lut = None
    if 'synthseg' in args.brain_seg:
        opt_args2.append("--brain_seg synthseg_precomp")
    else:
        opt_args2.append(f"--brain_seg {args.brain_seg}")
        if args.custom_LUT:
            args.custom_LUT = op.abspath(args.custom_LUT)
            lut_bn = op.basename(args.custom_LUT)
            lut_dir = op.dirname(args.custom_LUT)
            opt_args2.append(f'--custom_LUT /mnt/lut/{lut_bn}')
            bind_lut = f"{lut_dir}:/mnt/lut:ro"

    bind_list = [bind_model, bind_input, bind_output, bind_config]
    if bind_sublist:
        bind_list.append(bind_sublist)
    if preproc:
        bind_list.append(preproc)
    if bind_lut:
        bind_list.append(bind_lut)

    inner_cmd = ["shiva --containerized_all", input_, output, pred, config] + opt_args1 + opt_args2
    if args.anonymize:
        inner_cmd.append('--anonymize')

    command = build_exec_command(
        args.container_runtime,
        container_image,
        bind_list,
        not args.use_cpu,
        inner_cmd
    )

    print(command)

    subprocess.run(command, shell=True)


if __name__ == "__main__":
    main()
