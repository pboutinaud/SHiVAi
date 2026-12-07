#!/usr/bin/env python
"""Make a MOCK SHiVAi results folder from public scans, to demo ``shiva_web_report``.

The images are real (OpenNeuro ds007522, CC0, Barnes et al.,
doi:10.18112/openneuro.ds007522.v2.0.1); the "segmentations" are NOT model outputs:
WMH are thresholded periventricular FLAIR hyperintensities, and PVS, lacunes and
microbleeds are synthetic shapes. Use it only to try the report.

Input: a BIDS folder with, per subject/session, ``anat/*_T1w.nii.gz``,
``anat/*_FLAIR.nii.gz`` and optionally ``anat/*echo-5_part-mag_T2starw.nii.gz``
(used as the SWI). Preprocessing mimics SHiVAi's: 1 mm conform, 160x214x176 crop,
normalisation to the 99th percentile. The FLAIR is resampled to the T1 crop with
the scanner affines (no registration).

    python tests/make_web_report_demo.py BIDS_DIR OUT_RESULTS_DIR
"""
import sys
from pathlib import Path

import nibabel as nib
import numpy as np
import pandas as pd
from nibabel.processing import resample_from_to, resample_to_output
from scipy import ndimage

CROP = (160, 214, 176)
RNG = np.random.default_rng(7)


def conform(img):
    img = nib.as_closest_canonical(img)
    return resample_to_output(img, voxel_sizes=(1, 1, 1), order=1)


def head_mask(vol):
    thr = np.percentile(vol[vol > 0], 40)
    mask = ndimage.binary_opening(vol > thr, iterations=2)
    lab, n = ndimage.label(mask)
    if n:
        mask = lab == (np.argmax(np.bincount(lab.ravel())[1:]) + 1)
    return ndimage.binary_fill_holes(mask)


def crop_grid(img):
    """Target grid: 160x214x176 at 1 mm centred on the head (as SHiVAi crops on the brain)."""
    vol = img.get_fdata()
    com = np.array(ndimage.center_of_mass(head_mask(vol)))
    com[2] += 22  # the head mask includes the neck: the brain centre is higher
    start = np.round(com - np.array(CROP) / 2).astype(int)
    affine = img.affine.copy()
    affine[:3, 3] = nib.affines.apply_affine(img.affine, start)
    return affine


def to_grid(img, affine, order=1):
    return resample_from_to(img, (CROP, affine), order=order)


def normalise(img):
    vol = img.get_fdata().astype(np.float32)
    vol[vol < 0] = 0
    hi = np.percentile(vol[vol > 0], 99) if (vol > 0).any() else 1
    return nib.Nifti1Image(np.clip(vol / hi, 0, 1.2).astype(np.float32), img.affine)


def label(mask, min_size):
    lab, n = ndimage.label(mask, structure=np.ones((3, 3, 3)))
    sizes = np.bincount(lab.ravel())
    keep = np.zeros(n + 1, bool)
    keep[1:] = sizes[1:] >= min_size
    lab[~keep[lab]] = 0
    # renumber 1..n, largest first, like SHiVAi's labelling
    ids = [i for i in np.argsort(-sizes) if i and keep[i]]
    out = np.zeros_like(lab)
    for new, old in enumerate(ids, 1):
        out[lab == old] = new
    return out.astype(np.int16)


def ellipsoid(shape, centre, radii):
    grid = np.ogrid[tuple(slice(0, s) for s in shape)]
    return sum(((g - c) / r) ** 2 for g, c, r in zip(grid, centre, radii)) <= 1


def write_marker(out, marker, folder, sid, labelled, affine, region_of):
    d = out / 'segmentations' / folder / sid
    d.mkdir(parents=True, exist_ok=True)
    nib.save(nib.Nifti1Image(labelled, affine), d / f'labelled_{marker}.nii.gz')
    labels, counts = np.unique(labelled[labelled > 0], return_counts=True)
    regions = []
    for lab in labels:
        c = np.argwhere(labelled == lab).mean(axis=0)
        regions.append(region_of(nib.affines.apply_affine(affine, c), c))
    prefix = marker if folder.endswith('_segmentation') else f'{marker}_swi-space'
    pd.DataFrame({'Biomarker labels': labels, 'Cluster size': counts.astype(float),
                  'Biomarker region': regions}).to_csv(d / f'{prefix}_census.csv', index=False)
    # a native-space copy, which the report must ignore
    nib.save(nib.Nifti1Image(labelled, affine), d / f'labelled_{marker}_t1-native-space.nii.gz')


def make_subject(t1_path, flair_path, swi_path, sid, out):
    t1c = conform(nib.load(str(t1_path)))
    grid = crop_grid(t1c)
    t1 = normalise(to_grid(t1c, grid))
    t1v = t1.get_fdata()
    flair = normalise(to_grid(conform(nib.load(str(flair_path))), grid)) if flair_path else None

    stem = sid.split('/')[0]
    pdir = out / 'shiva_preproc' / 't1_preproc' / sid
    pdir.mkdir(parents=True, exist_ok=True)
    nib.save(t1, pdir / f'{stem}_T1_defaced_cropped_intensity_normed.nii.gz')
    nib.save(nib.Nifti1Image((t1v > 0.15).astype(np.uint8), grid), pdir / 'brainmask_cropped.nii.gz')
    if flair is not None:
        fdir = out / 'shiva_preproc' / 'flair_preproc' / sid
        fdir.mkdir(parents=True, exist_ok=True)
        nib.save(flair, fdir / 'flair_to_t1_defaced_cropped_intensity_normed.nii.gz')

    # rough anatomy from the T1: deep region, ventricles (dark T1 in the centre), white matter (bright T1)
    centre = np.array(CROP) / 2 + np.array([0, 4, 6])
    deep = ellipsoid(CROP, centre, (48, 66, 40))
    inner = ellipsoid(CROP, centre, (22, 40, 22))
    vent = ndimage.binary_opening(inner & (t1v < np.percentile(t1v[inner], 12)), iterations=1)
    lab, n = ndimage.label(vent)
    if n:
        sizes = np.bincount(lab.ravel()); sizes[0] = 0
        vent = np.isin(lab, np.argsort(-sizes)[:2])
    wm = deep & (t1v > np.percentile(t1v[deep], 55))
    dist_vent = ndimage.distance_transform_edt(~vent)

    def region_of(mm, vox):
        side = 'Right' if mm[0] > 0 else 'Left'
        v = np.clip(np.round(vox).astype(int), 0, np.array(CROP) - 1)
        if dist_vent[tuple(v)] <= 10:
            return f'{side} PV WM'
        if vox[2] < centre[2] - 8:
            return f'{side} BG'
        return f'{side} Deep WM'

    # WMH: bright periventricular FLAIR
    if flair is not None:
        fv = ndimage.gaussian_filter(flair.get_fdata(), 0.7)
        band = (dist_vent > 1) & (dist_vent < 12) & deep
        band &= t1v > np.percentile(t1v[deep], 45)  # white matter, not the caudate
        wmh = band & (fv > np.percentile(fv[band], 96))
        wmh = ndimage.binary_opening(wmh, iterations=1)
        write_marker(out, 'wmh', 'wmh_segmentation', sid, label(wmh, 5), grid, region_of)

        lac = np.zeros(CROP, bool)
        cands = np.argwhere(wm & (dist_vent > 8) & (dist_vent < 25))
        for c in cands[RNG.choice(len(cands), 3, replace=False)]:
            lac |= ellipsoid(CROP, c, RNG.uniform(1.5, 3.5, 3))
        write_marker(out, 'lac', 'lac_segmentation', sid, label(lac, 5), grid, region_of)

    # PVS: short, thin, mostly vertical tubes in white matter and basal ganglia
    pvs = np.zeros(CROP, bool)
    cands = np.argwhere(wm & (dist_vent > 4))
    for c in cands[RNG.choice(len(cands), 220, replace=False)]:
        direction = np.array([RNG.normal(0, .3), RNG.normal(0, .3), 1.0])
        direction /= np.linalg.norm(direction)
        for t in range(int(RNG.integers(3, 11))):
            p = np.round(c + t * direction).astype(int)
            if np.all(p >= 0) and np.all(p < CROP):
                pvs[tuple(p)] = True
    write_marker(out, 'pvs', 'pvs_segmentation', sid, label(pvs, 3), grid, region_of)

    if swi_path:
        swic = conform(nib.load(str(swi_path)))
        sgrid = crop_grid(swic)
        swi = normalise(to_grid(swic, sgrid))
        sdir = out / 'shiva_preproc' / 'swi_preproc' / sid
        sdir.mkdir(parents=True, exist_ok=True)
        nib.save(swi, sdir / f'{stem}_SWI_defaced_cropped_intensity_normed.nii.gz')
        nib.save(to_grid(swic, grid), sdir / 'swi_to_t1__Warped.nii.gz')  # must be ignored
        sv = swi.get_fdata()
        sdeep = ellipsoid(CROP, np.array(CROP) / 2, (50, 68, 42)) & (sv > np.percentile(sv, 50))
        cmb = np.zeros(CROP, bool)
        cands = np.argwhere(sdeep)
        for c in cands[RNG.choice(len(cands), 6, replace=False)]:
            cmb |= ellipsoid(CROP, c, (RNG.uniform(1, 2),) * 3)
        smid = np.array(CROP) / 2

        def swi_region(mm, vox):
            return ('Right' if mm[0] > 0 else 'Left') + (' lobar' if abs(vox[0] - smid[0]) > 25 else ' deep')
        write_marker(out, 'cmb', 'cmb_segmentation_swi-space', sid, label(cmb, 2), sgrid, swi_region)


def main(bids, out):
    bids, out = Path(bids), Path(out)
    for anat in sorted(bids.glob('sub-*/ses-*/anat')):
        sid = f'{anat.parent.parent.name}/{anat.parent.name}'
        t1 = next(anat.glob('*_T1w.nii.gz'))
        flair = next(anat.glob('*_FLAIR.nii.gz'), None)
        swi = next(anat.glob('*echo-5_part-mag_T2starw.nii.gz'), None)
        print('mock results for', sid)
        make_subject(t1, flair, swi, sid, out)
    qc = out / 'results_summary' / 'preproc_qc'
    qc.mkdir(parents=True, exist_ok=True)
    (qc / 'failed_qc.json').write_text('{}')


if __name__ == '__main__':
    main(*sys.argv[1:3])
