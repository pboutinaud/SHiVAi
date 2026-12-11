"""Tests for the interactive web report (shiva_web_report) on synthetic SHiVAi-like results."""
import base64
import gzip
import json
import re
import shutil
import subprocess
from pathlib import Path

import nibabel as nib
import numpy as np
import pandas as pd
import pytest

from shivai.scripts.web_report import main as cli_main
from shivai.web_report.build import build_report, encode_intensity, encode_labels
from shivai.web_report.clusters import cluster_table, summarise
from shivai.web_report.discover import discover_subjects, find_results_dir

SHAPE = (20, 24, 18)
AFFINE = np.array([[1., 0, 0, -10], [0, 1, 0, -12], [0, 0, 1, -9], [0, 0, 0, 1]])
ASSETS = Path(__file__).resolve().parents[1] / 'src' / 'shivai' / 'web_report' / 'assets'


def _save(data, path, affine=AFFINE):
    path.parent.mkdir(parents=True, exist_ok=True)
    nib.save(nib.Nifti1Image(data, affine), str(path))


def _labels():
    lab = np.zeros(SHAPE, np.int16)
    lab[2:5, 3:6, 4:6] = 1        # 18 voxels
    lab[10, 10, 10] = 2           # 1 voxel
    # 3: an L-shaped cluster whose centre of mass is outside it
    lab[14:18, 15, 8] = 3
    lab[14, 15:19, 8] = 3
    return lab


def make_results(root: Path, sid='sub-01', with_swi=True, census=True, sessions=False):
    """Write a minimal SHiVAi results tree for one subject."""
    res = root / 'results'
    rng = np.random.default_rng(0)
    t1 = rng.random(SHAPE).astype(np.float32)
    _save(t1, res / 'shiva_preproc' / 't1_preproc' / sid / f'{sid.split("/")[0]}_T1_defaced_cropped_intensity_normed.nii.gz')
    _save((t1 > 0.1).astype(np.uint8), res / 'shiva_preproc' / 't1_preproc' / sid / 'brainmask_cropped.nii.gz')
    _save(t1 * 2, res / 'shiva_preproc' / 'flair_preproc' / sid / 'flair_to_t1_defaced_cropped_intensity_normed.nii.gz')
    lab = _labels()
    for marker in ('pvs', 'wmh'):
        d = res / 'segmentations' / f'{marker}_segmentation' / sid
        _save(lab, d / f'labelled_{marker}.nii.gz')
        _save(lab * 0, d / f'labelled_{marker}_t1-native-space.nii.gz')  # must be ignored
        if census:
            pd.DataFrame({'Biomarker labels': [1, 2, 3], 'Cluster size': [18.0, 1.0, 7.0],
                          'Biomarker region': ['Left PV WM', 'Right Deep WM', 'Left BG']}
                         ).to_csv(d / f'{marker}_census.csv', index=False)
    if with_swi:
        swi_aff = AFFINE.copy()
        swi_aff[:3, 3] += 5
        _save(t1, res / 'shiva_preproc' / 'swi_preproc' / sid / 'SWI_cropped_intensity_normed.nii.gz', swi_aff)
        _save(t1, res / 'shiva_preproc' / 'swi_preproc' / sid / 'swi_to_t1__Warped.nii.gz')
        cmb = np.zeros(SHAPE, np.int16)
        cmb[6, 6, 6] = 1
        _save(cmb, res / 'segmentations' / 'cmb_segmentation_swi-space' / sid / 'labelled_cmb.nii.gz', swi_aff)
    return res


def decode_data_js(path: Path):
    text = path.read_text()
    subject = json.loads(re.search(r'window\.SHIVA_SUBJECT = (.*);\n', text).group(1))
    vols = dict(re.findall(r'  "([^"]+)": "([^"]*)",', text))
    return subject, vols


def load_b64(b64):
    return nib.Nifti1Image.from_bytes(gzip.decompress(base64.b64decode(b64)))


# ---------------------------------------------------------------- clusters
def test_cluster_table_geometry_and_census(tmp_path):
    lab = _labels()
    zooms_affine = np.diag([0.5, 1.0, 2.0, 1.0])
    img = nib.Nifti1Image(lab, zooms_affine)
    census = tmp_path / 'pvs_census.csv'
    pd.DataFrame({'Biomarker labels': [1, 3], 'Cluster size': [9.0, 7.0],
                  'Biomarker region': ['Left BG', 'Right BG']}).to_csv(census, index=False)

    rows = cluster_table(img, census)
    by = {r['label']: r for r in rows}
    assert [r['label'] for r in rows] == [1, 3, 2]  # largest first
    assert by[1]['voxels'] == 18 and by[1]['volume_mm3'] == 9.0 and by[1]['region'] == 'Left BG'
    assert by[2]['volume_mm3'] == pytest.approx(1.0)  # no census row: voxels * voxel volume
    assert by[2]['region'] == ''
    assert by[1]['bbox_vox'] == [[2, 3, 4], [4, 5, 5]]
    assert by[1]['centroid_vox'] == [3.0, 4.0, 4.5]
    assert by[1]['centroid_mm'] == [1.5, 4.0, 9.0]
    assert by[1]['extent_mm'] == [1.5, 3.0, 4.0]
    # the peak voxel is inside the cluster even when the centroid is not
    i, j, k = by[3]['peak_vox']
    assert lab[i, j, k] == 3
    assert lab[tuple(np.round(by[3]['centroid_vox']).astype(int))] != 3


def test_cluster_table_empty_and_summary():
    assert cluster_table(nib.Nifti1Image(np.zeros(SHAPE, np.int16), AFFINE)) == []
    assert summarise([]) == {'n_clusters': 0, 'total_mm3': 0.0, 'max_mm3': 0.0}
    rows = cluster_table(nib.Nifti1Image(_labels(), AFFINE))
    assert summarise(rows) == {'n_clusters': 3, 'total_mm3': 26.0, 'max_mm3': 18.0}


# ---------------------------------------------------------------- discovery
def test_discover_finds_images_markers_and_skips_native(tmp_path):
    res = make_results(tmp_path)
    (res / 'report' / 'sub-01').mkdir(parents=True)
    (res / 'report' / 'sub-01' / 'Shiva_report.pdf').write_bytes(b'%PDF')
    qc = res / 'results_summary' / 'preproc_qc'
    qc.mkdir(parents=True)
    (qc / 'failed_qc.json').write_text(json.dumps({'sub-01': ['bad registration']}))

    [subj] = discover_subjects(tmp_path)  # parent of results/ is accepted
    assert subj.subject_id == 'sub-01'
    assert set(subj.images) == {'t1', 'flair', 'swi'}
    assert subj.images['swi'].name == 'SWI_cropped_intensity_normed.nii.gz'  # not the T1-space warp
    assert subj.markers['pvs'].labelled.name == 'labelled_pvs.nii.gz'
    assert subj.markers['pvs'].census.name == 'pvs_census.csv'
    assert subj.markers['cmb'].space == 'swi' and subj.markers['wmh'].space == 't1'
    assert subj.markers['cmb'].census is None
    assert subj.pdf_report is not None
    assert subj.failed_qc == ['bad registration']
    assert subj.qc_checked


def test_discover_sessions(tmp_path):
    make_results(tmp_path, sid='sub-01/ses-A1', with_swi=False)
    make_results(tmp_path, sid='sub-01/ses-B2', with_swi=False)
    subjects = discover_subjects(tmp_path / 'results')
    assert all(not s.qc_checked and s.failed_qc == [] for s in subjects)  # no QC file: not checked
    assert [s.subject_id for s in subjects] == ['sub-01/ses-A1', 'sub-01/ses-B2']
    assert subjects[0].safe_id == 'sub-01_ses-A1'


def test_find_results_dir_rejects_other_folders(tmp_path):
    with pytest.raises(FileNotFoundError):
        find_results_dir(tmp_path)


# ---------------------------------------------------------------- encoding
def test_encoding_round_trip():
    lab = _labels() * 1000  # labels above 255 must survive
    img = load_b64(encode_labels(nib.Nifti1Image(lab, AFFINE)))
    assert np.array_equal(np.asanyarray(img.dataobj), lab)
    assert np.allclose(img.affine, AFFINE)

    data = np.linspace(0, 3, np.prod(SHAPE), dtype=np.float32).reshape(SHAPE)
    img = load_b64(encode_intensity(nib.Nifti1Image(data, AFFINE)))
    out = np.asanyarray(img.dataobj)
    assert out.dtype == np.uint8 and out.max() == 255 and out[0, 0, 0] == 0
    assert np.allclose(img.affine, AFFINE)


# ---------------------------------------------------------------- report
def test_build_report(tmp_path):
    make_results(tmp_path, sid='sub-01')
    make_results(tmp_path, sid='sub-02', with_swi=False, census=False)
    out = tmp_path / 'report'
    index = build_report(tmp_path / 'results', out, log=lambda *a: None)

    assert index == out / 'index.html'
    for name in ('niivue.umd.js', 'NIIVUE_LICENSE.txt', 'subject.js', 'index.js', 'report.css'):
        assert (out / 'assets' / name).stat().st_size > 0
    html = index.read_text()
    data = json.loads(re.search(r'window\.SHIVA_INDEX = (.*);</script>', html).group(1))
    assert [s['subject_id'] for s in data['subjects']] == ['sub-01', 'sub-02']
    assert data['subjects'][0]['markers']['pvs'] == {'n_clusters': 3, 'total_mm3': 26.0, 'max_mm3': 18.0}
    assert data['subjects'][0]['images'] == ['t1', 'flair', 'swi']
    assert 'cmb' not in data['subjects'][1]['markers']
    assert data['subjects'][0]['qc_checked'] is False  # no QC file in this results folder

    page = out / 'subjects' / 'sub-01'
    assert '../../assets/niivue.umd.js' in (page / 'index.html').read_text()
    subject, vols = decode_data_js(page / 'data.js')
    assert subject['spaces'] == {'t1': {'images': ['t1', 'flair'], 'markers': ['pvs', 'wmh']},
                                 'swi': {'images': ['swi'], 'markers': ['cmb']}}
    assert set(vols) == {'t1', 'flair', 'swi', 'lab_pvs', 'lab_wmh', 'lab_cmb'}
    assert np.array_equal(np.asanyarray(load_b64(vols['lab_pvs']).dataobj), _labels())
    assert subject['markers']['pvs']['clusters'][0]['region'] == 'Left PV WM'
    assert subject['markers']['wmh']['ref'] == 'flair'
    assert subject['warnings'] == []

    # no network access in what the report loads (vendored script only)
    for f in [index, page / 'index.html']:
        assert not re.search(r'(src|href)="https?://', f.read_text())


def test_build_report_no_images_and_subject_filter(tmp_path):
    make_results(tmp_path, sid='sub-01')
    make_results(tmp_path, sid='sub-02')
    out = tmp_path / 'report'
    build_report(tmp_path, out, subjects=['sub-02'], with_images=False, log=lambda *a: None)
    assert not (out / 'subjects' / 'sub-01').exists()
    subject, vols = decode_data_js(out / 'subjects' / 'sub-02' / 'data.js')
    assert vols == {} and subject['has_images'] is False
    assert len(subject['markers']['pvs']['clusters']) == 3


def test_build_report_warns_on_shape_mismatch(tmp_path):
    res = make_results(tmp_path, with_swi=False)
    _save(np.zeros((5, 5, 5), np.int16), res / 'segmentations' / 'wmh_segmentation' / 'sub-01' / 'labelled_wmh.nii.gz')
    build_report(res, tmp_path / 'report', log=lambda *a: None)
    subject, _ = decode_data_js(tmp_path / 'report' / 'subjects' / 'sub-01' / 'data.js')
    assert any('WMH' in w for w in subject['warnings'])


def test_build_report_refuses_to_write_into_results(tmp_path):
    res = make_results(tmp_path)
    with pytest.raises(ValueError):
        build_report(res, res / 'segmentations' / 'web', log=lambda *a: None)


def test_cli(tmp_path, capsys):
    make_results(tmp_path)
    assert cli_main(['--results', str(tmp_path), '--out', str(tmp_path / 'web'), '--title', 'Cohort A']) == 0
    assert 'Cohort A' in (tmp_path / 'web' / 'index.html').read_text()
    assert cli_main(['--results', str(tmp_path / 'nothing'), '--out', str(tmp_path / 'web2')]) == 1
    assert 'error' in capsys.readouterr().err


def test_build_report_link_images(tmp_path, capsys):
    res = make_results(tmp_path, sid='sub-01')
    out = tmp_path / 'web'
    assert cli_main(['--results', str(tmp_path), '--out', str(out), '--link_images']) == 0
    page = out / 'subjects' / 'sub-01'
    text = (page / 'data.js').read_text()
    subject, vols = decode_data_js(page / 'data.js')
    assert vols == {} and subject['linked'] and subject['has_images']
    links = json.loads(re.search(r'window\.SHIVA_LINKS = (\{.*?\});', text, re.S).group(1))
    assert set(links) == {'t1', 'flair', 'swi', 'lab_pvs', 'lab_wmh', 'lab_cmb'}
    for url in links.values():  # relative links that resolve to the results files
        assert not url.startswith(('/', 'http')) and (page / url).resolve().is_file()
    assert (page / links['lab_pvs']).resolve() == (
        res / 'segmentations' / 'pvs_segmentation' / 'sub-01' / 'labelled_pvs.nii.gz').resolve()
    assert (out / 'subjects' / 'sub-01' / 'data.js').stat().st_size < 50_000
    printed = capsys.readouterr().out
    assert f'--directory "{tmp_path.resolve()}"' in printed and 'web/index.html' in printed
    with pytest.raises(SystemExit):
        cli_main(['--results', str(tmp_path), '--out', str(out), '--link_images', '--no_images'])


def test_link_images_keeps_symlinks_inside_results(tmp_path):
    """A results folder made of symlinks to files elsewhere: links must stay inside it."""
    store = make_results(tmp_path / 'elsewhere', sid='sub-01', with_swi=False)
    res = tmp_path / 'proj' / 'results'
    for f in store.rglob('*'):
        if f.is_file():
            target = res / f.relative_to(store)
            target.parent.mkdir(parents=True, exist_ok=True)
            target.symlink_to(f)
    out = tmp_path / 'proj' / 'web'
    build_report(res, out, link_images=True, log=lambda *a: None)
    page = out / 'subjects' / 'sub-01'
    text = (page / 'data.js').read_text()
    links = json.loads(re.search(r'window\.SHIVA_LINKS = (\{.*?\});', text, re.S).group(1))
    assert set(links) == {'t1', 'flair', 'lab_pvs', 'lab_wmh'}
    for url in links.values():
        assert url.startswith('../../../results/')
        assert (page / url).is_file()


def test_discover_follows_symlinked_subject_folders(tmp_path):
    store = make_results(tmp_path / 'elsewhere', sid='sub-01', with_swi=False)
    res = tmp_path / 'proj' / 'results'
    for sub in ('segmentations/pvs_segmentation', 'segmentations/wmh_segmentation',
                'shiva_preproc/t1_preproc', 'shiva_preproc/flair_preproc'):
        (res / sub).mkdir(parents=True)
        (res / sub / 'sub-01').symlink_to(store / sub / 'sub-01', target_is_directory=True)
    (res / 'segmentations' / 'pvs_segmentation' / 'loop').symlink_to(res / 'segmentations', target_is_directory=True)
    [subj] = discover_subjects(res)
    assert subj.subject_id == 'sub-01'
    assert set(subj.images) == {'t1', 'flair'} and set(subj.markers) == {'pvs', 'wmh'}


@pytest.mark.skipif(shutil.which('node') is None, reason='node not installed')
@pytest.mark.parametrize('name', ['subject.js', 'index.js'])
def test_javascript_syntax(name):
    subprocess.run(['node', '--check', str(ASSETS / name)], check=True)
