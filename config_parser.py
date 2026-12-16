'''
Loads the yaml config, relative paths in it are resolved against the repo root
so it works the same from a notebook, a script or the IDE.

Usage:
    from config_parser import load_config
    cfg = load_config() # config.yaml
    cfg = load_config("my_run.yaml")
'''

from pathlib import Path
import yaml

REPO_ROOT = Path(__file__).resolve().parent
DEFAULT_CONFIG = REPO_ROOT / "config.yaml"

# (section, key) pairs holding paths
PATH_KEYS = [("dataset", "zarr_path"), ("train", "ckpt_dir"), ("train", "resume_from")]


def repo_path(p):
    if p is None:
        return None
    p = Path(p).expanduser()
    return str(p if p.is_absolute() else REPO_ROOT / p)


def load_config(path=DEFAULT_CONFIG):
    with open(repo_path(path)) as f:
        cfg = yaml.safe_load(f)
    for section, key in PATH_KEYS:
        if key in cfg.get(section, {}):
            cfg[section][key] = repo_path(cfg[section][key])
    return cfg
