#!/usr/bin/env python
"""Arrange SHiVAi-rs outputs as a SHiVAi ``results`` folder, to demo ``shiva_web_report``.

SHiVAi-rs (https://github.com/neurolabusc/SHiVAi-rs) runs SHiVAi's preprocessing and the
SHiVA PVS, WMH and lacune models, and writes, on the cropped 1 mm T1 grid SHiVAi segments on:
``<name>_t1.nii.gz``, ``<name>_flair.nii.gz``, ``<name>_brainmask.nii.gz`` and
``<name>_<marker>_clusters.nii.gz`` (one integer per cluster). This script copies them to the
paths SHiVAi uses and writes census files (label, size in mm³; no region column, as with
SHiVAi's ``--brain_seg shiva`` brain mask). SHiVAi-rs differs from SHiVAi in its FLAIR
registration (niimath instead of ANTs) and has no parcellation or CMB model.

Demo data: OpenNeuro ds007522 (CC0, Barnes et al., doi:10.18112/openneuro.ds007522.v2.0.1).

    shivai-rs --t1 T1w.nii.gz --flair FLAIR.nii.gz --pvs --wmh --lac --out rs/sub-01
    python tests/make_web_report_demo.py OUT_RESULTS_DIR sub-01/ses-01=rs/sub-01 [...]
"""
import json
import shutil
import sys
from pathlib import Path

import nibabel as nib
import numpy as np
import pandas as pd

MARKERS = ('pvs', 'wmh', 'lac')


def one(folder: Path, suffix: str):
    found = sorted(folder.glob(f'*_{suffix}.nii.gz'))
    return found[0] if found else None


def convert(rs_dir: Path, sid: str, out: Path):
    stem = sid.split('/')[0]
    t1 = one(rs_dir, 't1')
    if t1 is None:
        raise FileNotFoundError(f'No *_t1.nii.gz in {rs_dir}')
    t1_dir = out / 'shiva_preproc' / 't1_preproc' / sid
    t1_dir.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(t1, t1_dir / f'{stem}_T1_defaced_cropped_intensity_normed.nii.gz')
    mask = one(rs_dir, 'brainmask')
    if mask is not None:
        shutil.copyfile(mask, t1_dir / 'brainmask_cropped.nii.gz')
    flair = one(rs_dir, 'flair')
    if flair is not None:
        flair_dir = out / 'shiva_preproc' / 'flair_preproc' / sid
        flair_dir.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(flair, flair_dir / 'flair_to_t1_defaced_cropped_intensity_normed.nii.gz')

    for marker in MARKERS:
        clusters = one(rs_dir, f'{marker}_clusters')
        if clusters is None:
            continue
        seg_dir = out / 'segmentations' / f'{marker}_segmentation' / sid
        seg_dir.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(clusters, seg_dir / f'labelled_{marker}.nii.gz')
        prob = one(rs_dir, f'{marker}_probability')
        if prob is not None:
            shutil.copyfile(prob, seg_dir / f'{marker}_map.nii.gz')
        img = nib.load(str(clusters))
        lab = np.asanyarray(img.dataobj).astype(int)
        labels, counts = np.unique(lab[lab > 0], return_counts=True)
        vox = float(np.prod(img.header.get_zooms()[:3]))
        pd.DataFrame({'Biomarker labels': labels, 'Cluster size': counts * vox}).to_csv(
            seg_dir / f'{marker}_census.csv', index=False)

    for prov in rs_dir.glob('*shivai.json'):
        info = json.loads(prov.read_text())
        print(f'  {sid}: {info.get("software", "shivai-rs")} {info.get("version", "")}: '
              + ', '.join(f'{m["marker"]} {m["clusters"]} clusters' for m in info.get('markers', [])))


def main(out=None, *pairs):
    if out is None or not pairs:
        sys.exit(__doc__)
    out = Path(out)
    for pair in pairs:
        sid, rs_dir = pair.split('=', 1)
        convert(Path(rs_dir), sid, out)
    qc = out / 'results_summary' / 'preproc_qc'
    qc.mkdir(parents=True, exist_ok=True)
    (qc / 'failed_qc.json').write_text('{}')
    print(f'SHiVAi-style results written to {out}')


if __name__ == '__main__':
    main(*sys.argv[1:])
