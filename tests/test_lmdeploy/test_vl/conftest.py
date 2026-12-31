# Copyright (c) OpenMMLab. All rights reserved.
import hashlib
from pathlib import Path
from tempfile import TemporaryDirectory

import pytest
import requests
from filelock import FileLock
from huggingface_hub.constants import HF_HOME
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry


def _cached_media(url: str, sha256: str) -> str:
    """Share verified samples across test sessions and concurrent runners."""
    directory = Path(HF_HOME) / 'lmdeploy-test-media' / sha256
    path = directory / url.rsplit('/', 1)[-1]

    def valid_sample():
        return path.is_file() and hashlib.sha256(path.read_bytes()).hexdigest() == sha256

    if valid_sample():
        return str(path)

    directory.mkdir(parents=True, exist_ok=True)
    with FileLock(str(path) + '.lock'):
        # Another runner may have published the file while we waited.
        if valid_sample():
            return str(path)

        retries = Retry(total=3, backoff_factor=1, status_forcelist=(429, 500, 502, 503, 504))
        with requests.Session() as session:
            session.mount('https://', HTTPAdapter(max_retries=retries))
            response = session.get(url, timeout=30)
            response.raise_for_status()
            data = response.content
        if hashlib.sha256(data).hexdigest() != sha256:
            raise ValueError(f'Unexpected SHA-256 for {url}')

        with TemporaryDirectory(dir=directory) as tmp:
            staged = Path(tmp) / path.name
            staged.write_bytes(data)
            staged.replace(path)
    return str(path)


@pytest.fixture(scope='session')
def tiger_image_path():
    return _cached_media(
        'https://raw.githubusercontent.com/open-mmlab/mmdeploy/main/tests/data/tiger.jpeg',
        '303d9137e3f494f2fb83dc2fafa05c4143eab2316a0438a8335fe661ee8b97bf',
    )


@pytest.fixture(scope='session')
def video_clip_path():
    return _cached_media(
        'https://raw.githubusercontent.com/CUHKSZzxy/Online-Data/main/clip_3_removed.mp4',
        '67477df884282c04d1c01eda0bfecbc55a5b35590cafd5dd60e0d836093c3ee2',
    )


@pytest.fixture(scope='session')
def time_series_path():
    return _cached_media(
        'https://raw.githubusercontent.com/CUHKSZzxy/Online-Data/main/0092638_seism.npy',
        'c2b94653c6964b630038897a27cb6d276ff866d9ecd1f6419358b9407f0df62e',
    )
