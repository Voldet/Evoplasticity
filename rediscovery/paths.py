"""Resolve external resources from one relocatable JSON configuration.

Data and cache directories are relative to the JSON file. Entries in ``files``
are relative to ``data_dir``. Explicit command-line paths are relative to the
working directory, as with the original entrypoints.
"""

import hashlib
import json
import os
from pathlib import Path

DEFAULT_CONFIG = Path(__file__).resolve().parents[1] / 'paths.json'
PATH_OVERRIDES = ('data_dir', 'natural_images', 'vcd_rates', 'ibl_rates',
                  'lgn_csv', 'lgn_cache')


def add_arguments(parser, visual=False):
    """Add JSON configuration and existing resource overrides to a parser.

    Args:
        parser: Argument parser to update.
        visual: Whether to include the discovery-specific input overrides.
    """
    parser.add_argument(
        '--paths-config',
        type=Path,
        help='Path JSON file; defaults to the repository paths.json.')
    parser.add_argument(
        '--data-dir',
        type=Path,
        help='Override the data directory in the path configuration.')
    if visual:
        for name in PATH_OVERRIDES[1:]:
            parser.add_argument('--' + name.replace('_', '-'), type=Path)


def load_paths(config_file=None, data_dir=None, **overrides):
    """Load resource paths without opening data files or creating directories.

    Args:
        config_file: JSON file, or None for the repository's paths.json.
        data_dir: Optional data directory override relative to the working
            directory. Configured file names remain relative to this directory.
        **overrides: Explicit resource paths, such as lgn_csv or natural_images.
            None values leave the corresponding configured path unchanged.

    Returns:
        A dictionary of resolved pathlib.Path objects, including config_file
        and data_dir. Its remaining keys match the JSON resource names.
    """
    config_file = Path(os.path.abspath(config_file or DEFAULT_CONFIG))
    with config_file.open(encoding='utf-8') as handle:
        config = json.load(handle)
    root = Path(
        os.path.abspath(
            data_dir if data_dir is not None else config_file.parent /
            config['data_dir']))
    paths = {
        name: Path(os.path.abspath(root / value))
        for name, value in config['files'].items()
    }
    for name in ('lgn_cache', 'lgn_demo_movie', 'lgn_reference_activity',
                 'lgn_demo_plot'):
        paths[name] = Path(os.path.abspath(config_file.parent / config[name]))
    paths.update(config_file=config_file, data_dir=root)
    paths.update({
        name: Path(os.path.abspath(value))
        for name, value in overrides.items()
        if value is not None
    })
    return paths


def lgn_cache_dir(csv_path, base_dir):
    """Return a cache directory keyed by the LGN parameter file's contents.

    Args:
        csv_path: CSV file describing the fixed LGN filters.
        base_dir: Cache directory from the JSON configuration.

    Returns:
        A cache path that distinguishes different LGN parameter files.
    """
    digest = hashlib.sha256(Path(csv_path).read_bytes()).hexdigest()[:16]
    return Path(base_dir) / digest
