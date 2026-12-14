"""Find the subjects and files of a SHiVAi ``results`` folder.

Layout written by SHiVAi (see the README, "Results"):

    results/
      shiva_preproc/t1_preproc/<sub>[/<ses>]/*_cropped_intensity_normed.nii.gz
      shiva_preproc/flair_preproc/<sub>[/<ses>]/flair_to_t1_*cropped_intensity_normed.nii.gz
      shiva_preproc/swi_preproc/<sub>[/<ses>]/*_cropped_intensity_normed.nii.gz
      segmentations/<marker>_segmentation[_<acq>-space]/<sub>[/<ses>]/labelled_<marker>.nii.gz
      segmentations/<marker>_segmentation[_<acq>-space]/<sub>[/<ses>]/<marker>[_<acq>-space]_census.csv
      report/<sub>[/<ses>]/Shiva_report.pdf
      results_summary/preproc_qc/failed_qc.json

The T1 crop (1 mm, 160 x 214 x 176) is the space of PVS, WMH and lacunes, and the
FLAIR is registered into it. CMB are segmented in the SWI crop.
"""
from __future__ import annotations

import json
import os
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional

MARKERS = ('pvs', 'wmh', 'lac', 'cmb')
SEG_DIR_RE = re.compile(r'^(pvs|wmh|lac|cmb)_segmentation(?:_(?P<acq>[^/]+)-space)?$')
# Files in the preproc folders that are not the preprocessed image itself
_NOT_IMAGE = ('brainmask', 'brain_mask', 'mask', 'seg', 'parc', 'Warped', 'GenericAffine', 'bbox', 'cdg')


@dataclass
class MarkerFiles:
    marker: str
    labelled: Path
    census: Optional[Path] = None
    space: str = 't1'  # 't1' (T1 crop) or 'swi' (SWI crop)


@dataclass
class SubjectFiles:
    subject_id: str  # 'sub-01' or 'sub-01/ses-01'
    images: Dict[str, Path] = field(default_factory=dict)  # 't1', 'flair', 'swi'
    markers: Dict[str, MarkerFiles] = field(default_factory=dict)
    pdf_report: Optional[Path] = None
    failed_qc: List[str] = field(default_factory=list)  # failed QC metrics (empty: passed or not checked)
    qc_checked: bool = False  # a preprocessing QC file was found for the run

    @property
    def safe_id(self) -> str:
        """Folder-safe identifier: 'sub-01/ses-01' -> 'sub-01_ses-01'."""
        return re.sub(r'[^A-Za-z0-9._-]+', '_', self.subject_id.replace('/', '_'))


def _subject_dirs(root: Path) -> Dict[str, Path]:
    """Map subject IDs to the leaf folders below a per-subject sink folder.

    A leaf is a folder that contains files; its path relative to ``root`` is the
    subject ID ('sub-01' or 'sub-01/ses-01').
    """
    found = {}
    if not root.is_dir():
        return found
    seen = set()
    # os.walk with followlinks: subject folders may be symlinks to files stored elsewhere
    for dirpath, dirnames, filenames in os.walk(root, followlinks=True):
        real = os.path.realpath(dirpath)
        if real in seen:  # symlink loop
            dirnames[:] = []
            continue
        seen.add(real)
        dirnames.sort()
        folder = Path(dirpath)
        if folder != root and any((folder / f).is_file() for f in filenames):
            found.setdefault(folder.relative_to(root).as_posix(), folder)
    return dict(sorted(found.items()))


def _pick_image(folder: Path, prefer: str = '') -> Optional[Path]:
    """Pick the preprocessed (cropped, intensity-normalised) image of a preproc folder."""
    niftis = sorted(p for p in folder.iterdir()
                    if p.is_file() and p.name.endswith(('.nii', '.nii.gz')))
    if prefer:
        preferred = [p for p in niftis if prefer in p.name]
        if preferred:
            niftis = preferred
    normed = [p for p in niftis if 'intensity_normed' in p.name or 'img_normalized' in p.name]
    if normed:
        return normed[0]
    others = [p for p in niftis if not any(k in p.name for k in _NOT_IMAGE)]
    return others[0] if others else None


def _pick_labelled(folder: Path, marker: str) -> Optional[Path]:
    exact = folder / f'labelled_{marker}.nii.gz'
    if exact.exists():
        return exact
    cands = sorted(p for p in folder.glob(f'labelled_{marker}*.nii*') if 'native-space' not in p.name)
    return cands[0] if cands else None


def _read_failed_qc(results: Path) -> Optional[Dict[str, List[str]]]:
    """Subjects that failed the preprocessing QC, with the failed metrics; None without a QC file.

    SHiVAi writes ``{subject_id: [metric, ...]}`` (interfaces/post.py, QC_metrics_joiner).
    """
    qc_file = results / 'results_summary' / 'preproc_qc' / 'failed_qc.json'
    try:
        content = json.loads(qc_file.read_text())
    except (OSError, ValueError):
        return None
    if not isinstance(content, dict):
        return None
    return {str(sid): [str(m) for m in (metrics if isinstance(metrics, list) else [metrics])]
            for sid, metrics in content.items()}


def find_results_dir(path: Path) -> Path:
    """Accept the ``results`` folder or its parent (the ``--out`` of ``shiva``)."""
    path = Path(path).expanduser().resolve()
    if (path / 'results').is_dir() and not (path / 'segmentations').is_dir():
        path = path / 'results'
    if not ((path / 'segmentations').is_dir() or (path / 'shiva_preproc').is_dir()):
        raise FileNotFoundError(
            f'{path} does not look like a SHiVAi results folder '
            '(no "segmentations" or "shiva_preproc" folder inside).')
    return path


def discover_subjects(results: Path) -> List[SubjectFiles]:
    """List every subject of a SHiVAi results folder with the files the report uses."""
    results = find_results_dir(results)
    subjects: Dict[str, SubjectFiles] = {}

    def get(sid: str) -> SubjectFiles:
        return subjects.setdefault(sid, SubjectFiles(subject_id=sid))

    seg_root = results / 'segmentations'
    if seg_root.is_dir():
        for seg_dir in sorted(seg_root.iterdir()):
            match = SEG_DIR_RE.match(seg_dir.name)
            if not seg_dir.is_dir() or not match:
                continue
            marker = match.group(1)
            space = 'swi' if (marker == 'cmb' and match.group('acq')) else 't1'
            for sid, folder in _subject_dirs(seg_dir).items():
                labelled = _pick_labelled(folder, marker)
                if labelled is None:
                    continue
                census = sorted(folder.glob('*_census.csv'))
                get(sid).markers[marker] = MarkerFiles(marker, labelled, census[0] if census else None, space)

    preproc = results / 'shiva_preproc'
    for img_key, sub_dir, prefer in (('t1', 't1_preproc', ''),
                                     ('flair', 'flair_preproc', 'flair_to_t1'),
                                     ('swi', 'swi_preproc', '')):
        for sid, folder in _subject_dirs(preproc / sub_dir).items():
            if img_key == 'swi':  # SWI preproc also holds swi_to_t1__Warped (T1 space)
                img = _pick_image(folder)
                if img is not None and 'Warped' in img.name:
                    img = None
            else:
                img = _pick_image(folder, prefer)
            if img is not None:
                get(sid).images[img_key] = img

    failed = _read_failed_qc(results)
    for sid, subj in subjects.items():
        subj.qc_checked = failed is not None
        pdf = results / 'report' / sid / 'Shiva_report.pdf'
        if pdf.exists():
            subj.pdf_report = pdf
        # Nipype-era IDs may use '..' or '_' for the session separator
        for key in (sid, subj.safe_id, sid.replace('/', '..')):
            if failed and key in failed:
                subj.failed_qc = sorted(set(failed[key]))

    # SHiVAi without a T1 (CMB only) puts the SWI in 'swi_preproc' as image 1, and CMB in the SWI crop
    return [subjects[k] for k in sorted(subjects)]
