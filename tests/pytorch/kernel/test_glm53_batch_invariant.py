# Copyright (c) OpenMMLab. All rights reserved.
"""CUDA math policy is process-sticky: never apply it in the pytest parent."""
import os
import subprocess
import sys
from pathlib import Path

import pytest
import torch


@pytest.mark.skipif(not torch.cuda.is_available() or torch.cuda.get_device_capability()[0] != 9,
                    reason='GLM-5.3 BI requires Hopper')
def test_glm53_batch_invariant_subprocess():
    env = os.environ.copy()
    env.update(CUBLAS_WORKSPACE_CONFIG=':16:8', CUBLASLT_WORKSPACE_SIZE='1')
    cases = Path(__file__).with_name('_glm53_batch_invariant_cases.py')
    result = subprocess.run([sys.executable, '-m', 'pytest', '-q', str(cases)],
                            env=env, capture_output=True, text=True, timeout=600)
    assert result.returncode == 0, result.stdout + result.stderr
