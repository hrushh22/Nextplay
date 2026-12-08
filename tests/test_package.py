from importlib.metadata import version

import nextplay


def test_version_matches_metadata() -> None:
    assert nextplay.__version__ == version("nextplay")
