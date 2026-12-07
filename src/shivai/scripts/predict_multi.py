#!/usr/bin/env python

# # predict something from one multi-modal nifti images
# Tested with Python 3.7, Tensorflow 2.7
# @author : Philippe Boutinaud - Fealinx

import gc
import json
import importlib.util
import os
import sys
import inspect

import argparse
from pathlib import Path

import numpy as np
import nibabel as nib
from shivai.utils.misc import md5


# Script parameters
def predict_parser():
    parser = argparse.ArgumentParser(
        description="Run inference with tensorflow models(s) on images that may be built from several modalities"
    )

    parser.add_argument(
        "--subjects",
        type=str,
        help="List of the subjects name of the files given to --img1_files (must be in the same order). Not needed if a JSON file is given to --img1_files",
        nargs='+',
        required=False)

    parser.add_argument(
        "--img1_files",
        type=Path,
        help="List of the primary image files used by the model (separated by a space), or a JSON file containing the {subject: file_path} dictionary",
        nargs='+',
        required=True)

    parser.add_argument(
        "--img2_files",
        type=Path,
        help="List of the secondary image files used by the model (separated by a space), or a JSON file containing the {subject: file_path} dictionary. Only used in multi-modal predictions",
        nargs='*',
        required=False)

    parser.add_argument(
        "--mask_files",
        type=Path,
        help="List of the brain mask files (optional), or a JSON file containing the {subject: file_path} dictionary",
        nargs='*',
        required=False)

    parser.add_argument(
        "--out_dir",
        type=Path,
        help="path for the output file")

    parser.add_argument(
        "--foutname",
        default='{sub}_segmentation.nii.gz',
        help=('Output names of the files to be formated by replacing "{sub}" by the subect name '
              '(e.g. "{sub}_segmentation.nii.gz")')
    )

    parser.add_argument(
        "--model_dir",
        type=Path,
        help="Folder containing the AI models",
        required=True)

    parser.add_argument(
        "--descriptor",
        type=Path,
        required=True,
        help="JSON file describing info about the models")

    # parser.add_argument(
    #     "--acq_types",
    #     choices=['t1', 't2', 'flair', 'swi', 't2gre'],
    #     nargs='+',
    #     help='List of the acquisition modalities used for the prediction (in lower case)')

    parser.add_argument(
        '--batch_size',
        default=20,
        type=int,
        help='Number of images to load in RAM at the same time; inference runs one image at a time'
    )

    parser.add_argument(
        "--input_size",
        default=(160, 214, 176),
        type=lambda strtuple: tuple([int(i) for i in strtuple.split('x')]),
        help=('Expected input (and output) size of the volumes accepted by the model, '
              'given as a string separated by "x" (e.g. "160x214x176")')
    )

    parser.add_argument(
        '--use_cpu',
        default=0,
        type=int,
        required=False,
        help=('If other than 0, will run the model on CPUs (limiting usage by the given number). '
              'Note however that some model may not be compatible with CPUs, which will lead to a crash.')
    )

    parser.add_argument(
        "-g", "--gpu",
        type=int,
        help="Force the use of a given GPU, given by its ID")

    return parser


def main():
    import keras
    import tensorflow as tf
    pred_parser = predict_parser()
    args = pred_parser.parse_args()
    if args.img1_files[0].suffix == '.json':
        with open(args.img1_files[0], 'r') as f:
            img1_files_json = json.load(f)
        args.subjects = list(img1_files_json.keys())
        args.img1_files = [Path(img1_files_json[sub]) for sub in args.subjects]
        if args.img2_files is not None and args.img2_files[0].suffix == '.json':
            with open(args.img2_files[0], 'r') as f:
                img2_files_json = json.load(f)
            args.img2_files = [Path(img2_files_json[sub]) for sub in args.subjects]
        if args.mask_files is not None and args.mask_files[0].suffix == '.json':
            with open(args.mask_files[0], 'r') as f:
                mask_files_json = json.load(f)
            args.mask_files = [Path(mask_files_json[sub]) for sub in args.subjects]
    model_dir = args.model_dir  # type: Path
    descriptor = args.descriptor  # type: Path
    # Obtaining the absolute path to all the model files
    model_files = []  # type: list[Path]
    with open(descriptor) as f:
        meta_data = json.load(f)
    for mfile in meta_data['files']:
        mfilename = Path(mfile['name'])
        if not (model_dir / mfilename).exists():
            if mfilename.parts[0] == model_dir.parts[-1]:
                # model dir is in both model_dir and mfilename
                model_dir = model_dir.parent
        model_file = model_dir / mfilename
        model_files.append(model_file)

    notfound = []  # Doing it this way to found all the missing files in one pass
    badmd5 = []

    keras_model = None
    if 'script' in meta_data:
        keras_model = model_dir / meta_data['script']['name']
        if not keras_model.exists():
            notfound.append(str(keras_model))
        else:
            k_md5 = meta_data['script']['md5']
            k_hashmd5 = md5(keras_model)
            if k_hashmd5 != k_md5:
                badmd5.append(str(keras_model))

    savedModel = False  # Whether the model is a keras savedModel or an h5 file
    h5_models = False
    for model_file, file_data in zip(model_files, meta_data['files']):
        if not model_file.exists():
            notfound.append(str(model_file))
        else:
            hashmd5 = md5(model_file)
            if file_data["md5"] != hashmd5:
                badmd5.append(str(model_file))
            else:
                savedModel = model_file.is_dir()
                h5_models = model_file.suffix == '.h5'
    if notfound:
        raise ValueError('Some (or all) model files/folders were missing.\n'
                         'Please supply or mount a folder '
                         'containing the model files/folders with model weights.\n'
                         'Current problematic paths:\n\t' +
                         '\n\t'.join(notfound))
    if badmd5:
        raise ValueError("Mismatch between expected file from the model descriptor and the actual model file.\n"
                         "Files in question:\n\t" +
                         "\n\t".join(badmd5))
    if h5_models:
        raise NotImplementedError("Models in .h5 format are no longer supported. ")

    target = meta_data['target']
    if target == "MOD":
        # Specific case for modality classification
        modalities = meta_data['modalities']

    if keras_model:
        # Execute keras_model to have access to its classes
        # with open(keras_model) as kf:
        #     exec(kf.read())  # doesn't work when calling the script...
        spec = importlib.util.spec_from_file_location('kmodel', keras_model)
        kmodel = importlib.util.module_from_spec(spec)
        sys.modules['kmodel'] = kmodel
        globals()['kmodel'] = kmodel
        spec.loader.exec_module(kmodel)
        detected_classes = [c for c in dir(kmodel) if inspect.isclass(eval(f'kmodel.{c}'))]
        for modl_class in detected_classes:
            exec(f'{modl_class} = kmodel.{modl_class}')

    # iterating over the model files and the input image files
    img1_files = args.img1_files
    img2_files = args.img2_files
    sub_list = args.subjects
    modality_num = 2 if img2_files is not None else 1
    if len(img1_files) != len(sub_list):
        raise ValueError(f'Missmatch between the list of subects and of main image')
    if img2_files is not None and len(img1_files) != len(img2_files):
        raise ValueError('Missmatch between the number of main and secondary files')
    step = len(sub_list)//args.batch_size + int(bool(len(sub_list) % args.batch_size))

    if args.use_cpu:
        tf.config.set_visible_devices([], 'GPU')
        tf.config.threading.set_intra_op_parallelism_threads(args.use_cpu)
        tf.config.threading.set_inter_op_parallelism_threads(args.use_cpu)
    else:
        if args.gpu is not None:
            if args.gpu >= 0:
                os.environ['CUDA_VISIBLE_DEVICES'] = str(args.gpu)
            else:
                raise ValueError('GPU ID must be a positive integer (or 0). For CPU usage, use --use_cpu with the number of threads to use.')

    affine_dict = {}
    tmp_files = {}  # type: dict[str, Path]
    for fold, model_file in enumerate(model_files):
        # Load the model
        keras.backend.clear_session()
        gc.collect()
        print(f"Loading model file: {model_file}")
        if keras_model:
            model = keras.saving.load_model(model_file, custom_objects=None, compile=False)
        elif savedModel:
            model = tf.saved_model.load(model_file)
            infer = model.signatures["serving_default"]
            input_names = list(infer.structured_input_signature[1].keys())
            input_name = input_names[0]
        else:
            model = keras.models.load_model(
                model_file,
                compile=False,
                custom_objects={"tf": tf})
        for i in range(step):
            curr_slice = slice(i*args.batch_size, (i+1)*args.batch_size)
            input_images = np.zeros((len(sub_list[curr_slice]), *args.input_size, modality_num), dtype=np.float32)
            for j, (sub, in_file1) in enumerate(zip(sub_list[curr_slice], img1_files[curr_slice])):
                inIm = nib.load(in_file1)
                affine_dict[sub] = inIm.affine
                input_images[j, ..., 0] = inIm.get_fdata(dtype=np.float32)
                if img2_files is not None:
                    inIm = nib.load(img2_files[sub_list.index(sub)])
                    input_images[j, ..., 1] = inIm.get_fdata(dtype=np.float32)
            for j, sub in enumerate(sub_list[curr_slice]):
                image = input_images[j:j+1]
                if savedModel:
                    expected_dtype = infer.structured_input_signature[1][input_name].dtype
                    result = infer(**{input_name: tf.constant(image, dtype=expected_dtype)})
                    output_names = list(result.keys())
                    sub_pred = result[output_names[0]].numpy()[0].squeeze()
                    del result
                else:
                    sub_pred = model.predict(image, batch_size=1)[0].squeeze()
                # Save temp results for the current fold model
                sub_pred[sub_pred < 0.001] = 0  # Threshold to remove near-zero voxels
                if target == "MOD":
                    # Reusing tmp_files to directly store the predicted class here
                    tmp_files[f'{sub}_{fold}'] = sub_pred
                else:
                    subpred_im = nib.Nifti1Image(sub_pred.astype('float32'), affine=affine_dict[sub])
                    tmp_file = Path(f'tmp_{sub}_fold{fold}.nii.gz')
                    tmp_file.parent.mkdir(parents=True, exist_ok=True)  
                    nib.save(subpred_im, tmp_file)
                    tmp_files[f'{sub}_{fold}'] = tmp_file
    # Taking each fold's results and averaging them
    print('Averaging the results of each model (done for each subject)...')
    for i, sub in enumerate(sub_list):
        outname = Path(args.foutname.format(sub=sub))
        if args.out_dir:
            outname = args.out_dir / outname
        outname.parent.mkdir(parents=True, exist_ok=True)  
        if target == "MOD":
            pred_list = [tmp_files[f'{sub}_{fold}'] for fold in range(len(model_files))]
            mean_pred = np.mean(pred_list, axis=0)
            res_dict = {mod: float(mean_pred[j]) for j, mod in enumerate(modalities)}
            with open(str(outname).replace('.nii.gz', '.json'), 'w') as f:
                json.dump(res_dict, f, indent=4)
        else:
            pred_list = [nib.load(tmp_files[f'{sub}_{fold}']).get_fdata(dtype='float32').squeeze() for fold in range(len(model_files))]
            mean_pred = np.mean(pred_list, axis=0)
            if args.mask_files is not None:
                brainmask = nib.load(args.mask_files[sub_list.index(sub)]).get_fdata().astype(bool)
                mean_pred *= brainmask
            mean_pred_im = nib.Nifti1Image(mean_pred.astype('float32'),  affine=affine_dict[sub])
            stacked_pred_im = nib.Nifti1Image(np.stack(pred_list, axis=-1).astype('float32'), affine=affine_dict[sub])
            nib.save(mean_pred_im, outname)
            nib.save(stacked_pred_im, str(outname).replace('.nii.gz', '_by_fold.nii.gz'))
            for fold in range(len(model_files)):
                tmp_files[f'{sub}_{fold}'].unlink()


if __name__ == "__main__":
    main()
