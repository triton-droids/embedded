"""Installed and source-tree model asset lookup."""
from pathlib import Path


def assets_directory():
    local = Path(__file__).resolve().parents[1] / 'assets'
    if local.is_dir():
        return local
    from ament_index_python.packages import get_package_share_directory
    return Path(get_package_share_directory('humanoid_ball_chase')) / 'assets'
