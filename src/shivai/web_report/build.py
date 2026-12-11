"""Write the interactive HTML report: an index page and one page per subject.

Output layout (open ``index.html`` directly in a browser, no server needed):

    <out>/index.html
    <out>/assets/        niivue.umd.js (vendored), report.css, subject.js, index.js
    <out>/subjects/<subject>/index.html
    <out>/subjects/<subject>/data.js   images (base64 NIfTI) + cluster tables

Browsers block ``fetch`` and ES modules on ``file://`` pages, so the data are
loaded with classic ``<script>`` tags, which are allowed. Nothing is fetched from
the network: NiiVue is vendored and the images never leave the computer.

With ``link_images=True`` the images are not copied: ``data.js`` holds relative
links to the files in the results folder, which the page fetches. That needs the
report and the results to be served together over http (see ``serve_root``).
"""
from __future__ import annotations

import base64
import datetime
import gzip
import html
import json
import os
import shutil
import urllib.parse
from importlib import resources
from pathlib import Path
from typing import Dict, Iterable, List, Optional

import nibabel as nib
import numpy as np

from .clusters import cluster_table, summarise
from .discover import SubjectFiles, discover_subjects, find_results_dir

MARKER_INFO = {
    'pvs': {'name': 'PVS', 'long': 'Perivascular spaces', 'color': '#00c8ff', 'ref': 't1'},
    'wmh': {'name': 'WMH', 'long': 'White matter hyperintensities', 'color': '#ff8c1a', 'ref': 'flair'},
    'lac': {'name': 'Lacunes', 'long': 'Lacunes', 'color': '#c77dff', 'ref': 'flair'},
    'cmb': {'name': 'CMB', 'long': 'Cerebral microbleeds', 'color': '#ff3b5c', 'ref': 'swi'},
}
IMAGE_NAMES = {'t1': 'T1', 'flair': 'FLAIR', 'swi': 'SWI'}
ASSET_FILES = ('niivue.umd.js', 'NIIVUE_LICENSE.txt', 'report.css', 'subject.js', 'index.js')


def _asset_dir():
    return resources.files('shivai.web_report') / 'assets'


def _template(name: str) -> str:
    return (_asset_dir() / name).read_text(encoding='utf-8')


def _nifti_b64(img: nib.Nifti1Image) -> str:
    return base64.b64encode(gzip.compress(img.to_bytes(), compresslevel=6, mtime=0)).decode('ascii')


def encode_intensity(img: nib.Nifti1Image) -> str:
    """Quantise an image to uint8 for display (robust 0-99.9th percentile range)."""
    data = np.asarray(img.dataobj, dtype=np.float32)
    if data.ndim > 3:
        data = data.reshape(data.shape[:3])
    data = np.nan_to_num(data)
    nonzero = data[data > 0]
    hi = float(np.percentile(nonzero, 99.9)) if nonzero.size else float(data.max() or 1)
    hi = hi if hi > 0 else 1.0
    out = np.clip(np.rint(data / hi * 255), 0, 255).astype(np.uint8)
    new = nib.Nifti1Image(out, img.affine)
    new.header.set_qform(img.affine, code=1)
    new.header.set_sform(img.affine, code=1)
    new.header.set_zooms(img.header.get_zooms()[:3])
    return _nifti_b64(new)


def encode_labels(img: nib.Nifti1Image) -> str:
    data = np.rint(np.asarray(img.dataobj)).astype(np.int64)
    if data.ndim > 3:
        data = data.reshape(data.shape[:3])
    dtype = np.int16 if data.max() < 32767 else np.int32
    new = nib.Nifti1Image(data.astype(dtype), img.affine)
    new.header.set_qform(img.affine, code=1)
    new.header.set_sform(img.affine, code=1)
    new.header.set_zooms(img.header.get_zooms()[:3])
    return _nifti_b64(new)


def _rel(path: Optional[Path], start: Path) -> Optional[str]:
    if path is None:
        return None
    return Path(os.path.relpath(path, start)).as_posix()


def _url(path: Path, start: Path) -> str:
    """Relative URL from a page folder to a file (for --link_images).

    Symlinks are kept as they are (not resolved), so a results folder made of links to files
    stored elsewhere still gives URLs inside the served folder; http.server follows them.
    """
    return urllib.parse.quote(_rel(Path(os.path.abspath(path)), start))


def serve_root(results: Path, out_dir: Path) -> Path:
    """Deepest folder containing both the report and the results: serve it for --link_images."""
    return Path(os.path.commonpath([Path(results).resolve(), Path(out_dir).resolve()]))


def build_subject(subj: SubjectFiles, out_dir: Path, with_images: bool = True,
                  results: Optional[Path] = None, link_images: bool = False) -> dict:
    """Write one subject page and return its summary for the index."""
    page_dir = out_dir / 'subjects' / subj.safe_id
    page_dir.mkdir(parents=True, exist_ok=True)
    embed = with_images and not link_images
    link = with_images and link_images

    spaces: Dict[str, dict] = {}
    images_b64: Dict[str, str] = {}
    links: Dict[str, str] = {}
    shapes = {}
    for key, path in sorted(subj.images.items(), key=lambda kv: list(IMAGE_NAMES).index(kv[0])):
        img = nib.load(str(path))
        shapes[key] = img.shape[:3]
        space = 'swi' if key == 'swi' else 't1'
        spaces.setdefault(space, {'images': [], 'markers': []})['images'].append(key)
        if embed:
            images_b64[key] = encode_intensity(img)
        elif link:
            links[key] = _url(path, page_dir)

    markers = {}
    summary = {}
    warnings = []
    for marker in ('pvs', 'wmh', 'lac', 'cmb'):
        mf = subj.markers.get(marker)
        if mf is None:
            continue
        img = nib.load(str(mf.labelled))
        rows = cluster_table(img, mf.census)
        space = mf.space
        ref_key = 'swi' if space == 'swi' else 't1'
        if ref_key not in shapes:  # e.g. CMB-only run: the SWI is image 1 in swi_preproc
            ref_key = next((k for k in shapes if (k == 'swi') == (space == 'swi')), None)
        if ref_key is not None and tuple(img.shape[:3]) != tuple(shapes[ref_key]):
            warnings.append(f'{MARKER_INFO[marker]["name"]}: label map shape {img.shape[:3]} differs from '
                            f'{IMAGE_NAMES[ref_key]} {shapes[ref_key]}; overlay may be misplaced.')
        spaces.setdefault(space, {'images': [], 'markers': []})['markers'].append(marker)
        markers[marker] = {**MARKER_INFO[marker], 'space': space, 'clusters': rows,
                           'census': _rel(mf.census, page_dir)}
        summary[marker] = summarise(rows)
        if embed:
            images_b64[f'lab_{marker}'] = encode_labels(img)
        elif link:
            links[f'lab_{marker}'] = _url(mf.labelled, page_dir)

    data = {
        'subject_id': subj.subject_id,
        'results': str(results) if results else '',
        'spaces': spaces,
        'image_names': {k: IMAGE_NAMES[k] for k in IMAGE_NAMES if k in subj.images},
        'markers': markers,
        'pdf_report': _rel(subj.pdf_report, page_dir),
        'failed_qc': subj.failed_qc,
        'warnings': warnings,
        'has_images': bool(with_images and subj.images),
        'linked': bool(link and subj.images),
    }
    head = ('/* Generated by shiva_web_report. Images are read from the results folder (--link_images). */'
            if link else '/* Generated by shiva_web_report. Contains image data: keep it with the rest of the report. */')
    js = [head,
          'window.SHIVA_SUBJECT = ' + json.dumps(data, separators=(',', ':')) + ';',
          'window.SHIVA_LINKS = ' + json.dumps(links, indent=1) + ';',
          'window.SHIVA_VOLUMES = {']
    js += [f'  {json.dumps(k)}: "{v}",' for k, v in images_b64.items()]
    js.append('};')
    (page_dir / 'data.js').write_text('\n'.join(js) + '\n', encoding='utf-8')

    page = _template('subject.html').replace('{{TITLE}}', html.escape(subj.subject_id))
    (page_dir / 'index.html').write_text(page, encoding='utf-8')
    return {'subject_id': subj.subject_id, 'href': f'subjects/{subj.safe_id}/index.html',
            'images': [k for k in IMAGE_NAMES if k in subj.images], 'markers': summary, 'failed_qc': subj.failed_qc,
            'qc_checked': subj.qc_checked,
            'pdf_report': _rel(subj.pdf_report, out_dir)}


def build_report(results: Path, out_dir: Path, subjects: Optional[Iterable[str]] = None,
                 with_images: bool = True, title: str = 'SHiVAi results', log=print,
                 link_images: bool = False) -> Path:
    """Build the report for a SHiVAi ``results`` folder. Returns the index path.

    ``link_images``: do not copy the images; the pages read them from ``results``,
    which only works when ``serve_root(results, out_dir)`` is served over http.
    """
    results = find_results_dir(results)
    out_dir = Path(out_dir).expanduser().resolve()
    protected = [results / 'segmentations', results / 'shiva_preproc', results / 'report']
    if out_dir == results or any(p == out_dir or p in out_dir.parents for p in protected):
        raise ValueError(f'Choose an output folder outside {results} (or a new subfolder of it).')
    found = discover_subjects(results)
    if subjects:
        wanted = set(subjects)
        found = [s for s in found if s.subject_id in wanted or s.safe_id in wanted]
    if not found:
        raise FileNotFoundError(f'No subjects with SHiVAi outputs found in {results}')

    assets = out_dir / 'assets'
    assets.mkdir(parents=True, exist_ok=True)
    for name in ASSET_FILES:
        with resources.as_file(_asset_dir() / name) as src:
            shutil.copyfile(src, assets / name)

    entries: List[dict] = []
    for n, subj in enumerate(found, 1):
        log(f'[{n}/{len(found)}] {subj.subject_id}')
        entries.append(build_subject(subj, out_dir, with_images=with_images, results=results,
                                     link_images=link_images))

    present = [m for m in MARKER_INFO if any(m in e['markers'] for e in entries)]
    index_data = {
        'title': title,
        'results': str(results),
        'generated': datetime.datetime.now().isoformat(timespec='seconds'),
        'linked': bool(with_images and link_images),
        'markers': {m: MARKER_INFO[m] for m in present},
        'subjects': entries,
    }
    page = (_template('index.html')
            .replace('{{TITLE}}', html.escape(title))
            .replace('{{DATA}}', json.dumps(index_data).replace('</', '<\\/')))
    index = out_dir / 'index.html'
    index.write_text(page, encoding='utf-8')
    return index
