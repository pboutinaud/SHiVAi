#!/usr/bin/env python
"""Build an interactive HTML report from a SHiVAi results folder.

Example:
    shiva_web_report --results /myProject/shiva_results/results --out /myProject/shiva_web_report
"""
import argparse
import sys
from pathlib import Path

from shivai.web_report.build import build_report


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
    parser.add_argument('--no_images', action='store_true',
                        help='Tables only: do not embed images (much smaller report)')
    parser.add_argument('--title', default='SHiVAi results', help='Title of the index page')
    return parser


def main(argv=None):
    args = build_parser().parse_args(argv)
    try:
        index = build_report(args.results, args.out, subjects=args.sub_names,
                             with_images=not args.no_images, title=args.title)
    except (FileNotFoundError, ValueError) as err:
        print(f'shiva_web_report: error: {err}', file=sys.stderr)
        return 1
    print(f'Report written: {index}')
    print('Open it in a browser (double-click, or: python -m webbrowser -t file://...). '
          'It contains images: share it only as you would share the data.')
    return 0


if __name__ == '__main__':
    sys.exit(main())
