#!/usr/bin/env python
"""Build an interactive HTML report from a SHiVAi results folder.

Example:
    shiva_web_report --results /myProject/shiva_results/results --out /myProject/shiva_web_report
"""
import argparse
import sys
from pathlib import Path

from shivai.web_report.build import build_report, serve_root
from shivai.web_report.discover import find_results_dir


def build_parser():
    parser = argparse.ArgumentParser(
        prog='shiva_web_report',
        description='Build an interactive HTML report (subject index, synced T1/FLAIR viewers, '
                    'cluster tables) from SHiVAi results. Open <out>/index.html in a browser; '
                    'no server or internet connection is needed.')
    parser.add_argument('--results', required=True, type=Path,
                        help='SHiVAi "results" folder (or the --out folder of the run that contains it)')
    parser.add_argument('--out', required=True, type=Path,
                        help='Folder to write the report to (created if needed)')
    parser.add_argument('--sub_names', nargs='+', metavar='ID',
                        help='Only these subjects, e.g. sub-01 or sub-01/ses-01 (default: all)')
    images = parser.add_mutually_exclusive_group()
    images.add_argument('--no_images', action='store_true',
                        help='Tables only: do not embed images (much smaller report)')
    images.add_argument('--link_images', action='store_true',
                        help='Do not copy the images into the report: the pages read them from the '
                             'results folder. The report then has to be opened through a local web '
                             'server that can see both folders (the command is printed at the end)')
    parser.add_argument('--title', default='SHiVAi results', help='Title of the index page')
    return parser


def main(argv=None):
    args = build_parser().parse_args(argv)
    try:
        index = build_report(args.results, args.out, subjects=args.sub_names,
                             with_images=not args.no_images, title=args.title,
                             link_images=args.link_images)
    except (FileNotFoundError, ValueError) as err:
        print(f'shiva_web_report: error: {err}', file=sys.stderr)
        return 1
    print(f'Report written: {index}')
    if args.link_images:
        root = serve_root(find_results_dir(args.results), index.parent)
        page = index.relative_to(root).as_posix()
        if root == Path(root.anchor) or root == Path.home().resolve() or len(root.parts) < 3:
            print(f'Warning: the report and the results only share the folder {root}; serving it would '
                  'expose everything under it. Put the report next to the results instead, e.g. '
                  '--out <run folder>/web_report.', file=sys.stderr)
        print('The images are read from the results folder, so open the report through a local server '
              'that serves both folders, on the computer that holds them:\n'
              f'    python -m http.server 8000 --bind 127.0.0.1 --directory "{root}"\n'
              f'then open http://127.0.0.1:8000/{page}\n'
              'From another computer: ssh -L 8000:127.0.0.1:8000 <server>, then the same address. '
              'Anyone who can reach that server can read every file under the folder.')
        return 0
    print('Open it in a browser (double-click, or: python -m webbrowser -t file://...). '
          'It contains images: share it only as you would share the data.')
    return 0


if __name__ == '__main__':
    sys.exit(main())
