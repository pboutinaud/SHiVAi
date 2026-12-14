"""Per-cluster table (size, location) from SHiVAi labelled cluster maps."""
from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Optional

import nibabel as nib
import numpy as np
import pandas as pd
from scipy import ndimage


def _read_census(census_csv: Optional[Path]) -> Dict[int, dict]:
    """Region and volume per cluster label from a SHiVAi ``*_census.csv``."""
    if census_csv is None or not Path(census_csv).exists():
        return {}
    df = pd.read_csv(census_csv)
    if 'Biomarker labels' not in df.columns:
        return {}
    out = {}
    for _, row in df.iterrows():
        entry = {}
        if 'Cluster size' in row and pd.notna(row['Cluster size']):
            entry['volume_mm3'] = float(row['Cluster size'])
        if 'Biomarker region' in row and pd.notna(row['Biomarker region']):
            entry['region'] = str(row['Biomarker region'])
        out[int(row['Biomarker labels'])] = entry
    return out


def cluster_table(labelled_img: nib.Nifti1Image, census_csv: Optional[Path] = None) -> List[dict]:
    """Describe each cluster of a labelled map (one integer per cluster).

    Returns one dict per cluster, largest first, with:
        label, voxels, volume_mm3, region (from the census, if any),
        centroid_vox / centroid_mm (centre of mass),
        peak_vox / peak_mm (the cluster voxel nearest the centroid, always inside
        the cluster, unlike the centroid of a curved WMH),
        bbox_vox ([[i0, j0, k0], [i1, j1, k1]], inclusive) and extent_mm.
    """
    data = np.asanyarray(labelled_img.dataobj)
    if data.ndim > 3:
        data = data.reshape(data.shape[:3])
    data = np.rint(data).astype(np.int64)
    data[data < 0] = 0
    affine = labelled_img.affine
    zooms = np.asarray(labelled_img.header.get_zooms()[:3], dtype=float)
    vox_vol = float(np.prod(zooms))
    census = _read_census(census_csv)

    labels = np.unique(data[data > 0])
    if labels.size == 0:
        return []
    counts = np.bincount(data.ravel())
    slices = ndimage.find_objects(data)
    rows = []
    for lab in labels:
        sl = slices[lab - 1]
        if sl is None:
            continue
        sub = data[sl] == lab
        idx = np.argwhere(sub)
        offset = np.array([s.start for s in sl])
        centroid = idx.mean(axis=0) + offset
        nearest = idx[np.argmin(((idx + offset - centroid) ** 2).sum(axis=1))] + offset
        bbox = [[int(s.start) for s in sl], [int(s.stop - 1) for s in sl]]
        extent = (np.array(bbox[1]) - np.array(bbox[0]) + 1) * zooms
        info = census.get(int(lab), {})
        rows.append({
            'label': int(lab),
            'voxels': int(counts[lab]),
            'volume_mm3': round(info.get('volume_mm3', counts[lab] * vox_vol), 3),
            'region': info.get('region', ''),
            'centroid_vox': [round(float(v), 2) for v in centroid],
            'centroid_mm': [round(float(v), 2) for v in nib.affines.apply_affine(affine, centroid)],
            'peak_vox': [int(v) for v in nearest],
            'peak_mm': [round(float(v), 2) for v in nib.affines.apply_affine(affine, nearest)],
            'bbox_vox': bbox,
            'extent_mm': [round(float(v), 2) for v in extent],
        })
    rows.sort(key=lambda r: (-r['volume_mm3'], r['label']))
    return rows


def summarise(rows: List[dict]) -> dict:
    """Count and total volume, as in SHiVAi's stats CSV ('Whole brain')."""
    vols = [r['volume_mm3'] for r in rows]
    return {
        'n_clusters': len(rows),
        'total_mm3': round(float(np.sum(vols)), 2) if vols else 0.0,
        'max_mm3': round(float(np.max(vols)), 2) if vols else 0.0,
    }
