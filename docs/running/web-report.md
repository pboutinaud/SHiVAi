# Interactive web report

`shiva_web_report` turns a SHiVAi `results` folder into a set of web pages for reviewing the
segmentations, subject by subject:

- an **index page** listing every subject, with the number and total volume of the clusters of each
  marker, the preprocessing QC flag and a link to the PDF report. The QC column reads
  `results_summary/preproc_qc/failed_qc.json`: **Failed** (hover for the failed metrics) when SHiVAi
  flagged the subject (a metric that is an outlier in the run, from 10 subjects up, or a failed
  intensity normalisation), **OK** when it did not, and **–** when the results folder has no QC file
  (for example a folder of links to other results), so nothing was checked;
- a **subject page** with synchronised T1 and FLAIR viewers (a large axial slice, with coronal and
  sagittal slices below) and switchable PVS, WMH, lacune and CMB overlays;
- next to the viewers, the **list of clusters** of each marker, with volume, brain region and
  position. Selecting a cluster moves the viewers to it and shows a zoomed view of it; clicking a
  cluster in the images selects it in the list.

The report runs from the files alone: open `index.html` in a browser, by double-clicking it or from
a file manager. It needs no server and no internet connection, and no image leaves your computer.

## Run

After a SHiVAi run (or on any earlier `results` folder):

```bash
shiva_web_report --results /myHome/myProject/shiva_results/results \
    --out /myHome/myProject/shiva_web_report
```

Then open `/myHome/myProject/shiva_web_report/index.html`.

| Option | Meaning |
| --- | --- |
| `--results` | The `results` folder of a SHiVAi run, or the `--out` folder that contains it |
| `--out` | Folder to write the report to (created if needed; not inside `segmentations` or `shiva_preproc`) |
| `--sub_names` | Only these subjects, e.g. `sub-01` or `sub-01/ses-01` (default: all) |
| `--no_images` | Cluster tables only, without images: a much smaller report |
| `--link_images` | Do not copy the images into the report: the pages read them from the results folder, through a local server (see [Keeping the images on the server](#keeping-the-images-on-the-server)) |
| `--title` | Title of the index page |

The command only reads the results folder. It needs NumPy, nibabel, SciPy and pandas (installed with
SHiVAi), but not TensorFlow, ANTs or a container, so it can be run on a laptop on a copy of the results.

## What it shows

| Marker | Cluster map used | Shown on |
| --- | --- | --- |
| PVS | `segmentations/pvs_segmentation/<subject>/labelled_pvs.nii.gz` | T1 and FLAIR (T1 crop) |
| WMH | `segmentations/wmh_segmentation/<subject>/labelled_wmh.nii.gz` | T1 and FLAIR (T1 crop) |
| Lacunes | `segmentations/lac_segmentation/<subject>/labelled_lac.nii.gz` | T1 and FLAIR (T1 crop) |
| CMB | `segmentations/cmb_segmentation_<swi>-space/<subject>/labelled_cmb.nii.gz` | SWI (SWI crop) |

The images are the preprocessed ones in `shiva_preproc` (1 mm, cropped, intensity-normalised): the
space in which the models segmented. CMB are segmented in the SWI crop, so they are shown on the SWI;
selecting a microbleed switches the page to it (**T1 crop** / **SWI crop** buttons).

For each cluster the list gives:

- **#**: the cluster's label in the labelled map, as in the `*_census.csv` files;
- **Volume** in mm³ and **Region**, read from the census file (the region is empty without a
  parcellation, e.g. with `--brain_seg shiva`);
- **x, y, z**: a voxel of the cluster near its centre, in scanner millimetres. For a curved cluster,
  such as a periventricular WMH, the centre of mass can fall outside it; this voxel cannot.

The counts and volumes on the index page are whole-brain values computed from the labelled maps,
so they match the "Whole brain" rows of the `*_stats.csv` files.

## Using the subject page

- Click in an image to move the crosshair in all panels; scroll to change slice; **Ctrl**/**⌘** +
  scroll (or a trackpad pinch) to zoom; **Shift** + drag (or middle-drag) to pan; right-drag to change
  the contrast. These work in the zoomed view too. A reminder is shown under the viewers.
  **Reset view** undoes zoom, pan and contrast in every panel and re-centres the zoomed view on the
  selected cluster.
- Tick or untick a marker in the top bar to show or hide its overlay; the slider sets the opacity.
  Both apply to the zoomed view too.
  **Radiological** shows the left hemisphere on the right of the screen.
- In the cluster list, filter by region or minimum volume, sort by any column, and move through the
  clusters with the ↑ and ↓ keys. The zoomed view highlights the selected cluster in yellow, on the
  FLAIR for WMH and lacunes, on the T1 for PVS and on the SWI for CMB (the menu above it changes this).

## Reviewing: removing and splitting clusters

If a cluster is a false positive, tick its box in the **Remove** column (or select it and press `x`
or `Delete`). It disappears from the overlays and is struck through in the list; untick it, or use
**Restore all**, to bring it back.

If a cluster joins two lesions, or a lesion and a false positive, split it:

1. Select the cluster and click **Split** under the zoomed view. The zoomed view gets larger
   (axial on the left, coronal and sagittal on the right; its frame turns yellow) and the main
   viewers narrower, keeping the whole-brain context.
2. Draw around the part to separate, on a slice of the zoomed view where the two parts can be told
   apart (any of the three planes). With **Freehand** the outline is closed and filled when you
   release the mouse; with **Ellipse**, drag from one corner of the ellipse to the opposite one.
3. The preview shows the part to separate in white and the rest in yellow, with their volumes and
   centres. With **Grow in 3D**, every voxel of the cluster goes to the nearer part, measured through
   the cluster from what you drew and from the rest of the cluster on that slice, so the split
   follows the lesion's shape across slices. If it spreads too far, draw on another slice too;
   **Clear** starts again. **Cut through slices** instead extends the drawing straight through
   all slices, for parts that lie side by side.
4. **Apply** gives the separated part the next free label (shown as e.g. `153 ←1` in the list,
   with its own volume and position, and the region of the cluster it came from) and selects it,
   ready to be removed with `x` if it is a false positive. **Cancel** (or `Esc`) leaves the cluster
   as it was; **Undo split** below the list undoes the last split of the marker.

**Save cleaned** (bottom right) downloads the cluster map of the current marker after review, as
`<subject>_labelled_<marker>_cleaned.nii.gz`: same grid, affine and data type as
`labelled_<marker>.nii.gz`, with the removed clusters set to 0, the split parts under their new
labels and every other label unchanged, so it can replace the original in later analyses. Its header
description says how many clusters were removed and split. The file is made in the browser: nothing
is written to the results folder. After splits, the cluster counts differ from the PDF report and
the census files, which describe the original map.

Removals and splits are remembered by the browser for that report and subject (they survive a page
reload, and the **Review** column of the index page lists them), but not in the report files:
another computer or browser shows the report as it was built. Save the cleaned maps to keep the
review. The counts and volumes on the index page are those of the original maps.

## Size and sharing

The images are stored with the pages, as compressed 8-bit copies for display (labels are stored
exactly). Expect about 5 to 13 MB per subject, plus 2.2 MB shared by all subjects for the viewer
([NiiVue](https://github.com/niivue/niivue), BSD-2-Clause, included in SHiVAi): about 2 GB for 200
subjects on disk, although a browser only ever loads the subject page you open. Use `--no_images`
for a quick look at a large cohort, or `--link_images` to read the images from the results folder
instead of copying them.

The report contains the participants' images and subject IDs: store and share it as you would the
data.

## Keeping the images on the server

With `--link_images`, the report holds no images: each subject page reads the preprocessed images
and cluster maps from the `results` folder when it is opened. The report itself is then small
(about 2.5 MB, the viewer, whatever the number of subjects), and copying it copies no images. It
still contains the subject IDs and cluster tables.

Such a report cannot be opened by double-clicking `index.html`: the browser has to get it from a
local web server that can see both the report and the results. Put the report next to the results,
for example in the run folder, and serve that folder on the computer that holds the data:

```bash
shiva_web_report --results /data/myProject/shiva_results/results \
    --out /data/myProject/shiva_results/web_report --link_images
python -m http.server 8000 --bind 127.0.0.1 --directory /data/myProject/shiva_results
```

and open `http://127.0.0.1:8000/web_report/index.html` (the command prints the exact lines). To view
it from your own computer, open an SSH tunnel to the server and use the same address:

```bash
ssh -L 8000:127.0.0.1:8000 me@dataserver
```

Keep `--bind 127.0.0.1`: `http.server` has no login, and without it anyone on the network could read
every file under the served folder. The images still travel to the browser that views them (and may
stay in its cache), so this keeps the data from being copied in bulk, not from being seen by the
people who can open the report. **Save cleaned** saves to the computer running the browser.

If a browser refuses to show the images from a file (some browsers restrict pages opened from
disk), serve the folder locally instead and open the address it prints:

```bash
python -m http.server 8000 --bind 127.0.0.1 --directory /myHome/myProject/shiva_web_report
```
