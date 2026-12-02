# Copyright (c) OpenMMLab. All rights reserved.
import argparse
import json
from pathlib import Path

from lmdeploy import GenerationConfig, PytorchEngineConfig, pipeline


def load_ncp_engine_config(model_path: str | Path) -> PytorchEngineConfig:
    """Read the checkpoint settings for the LMDeploy PyTorch backend."""
    with (Path(model_path) / 'config.json').open(encoding='utf-8') as f:
        config = json.load(f)
    rope = config.get('rope_parameters') or config.get('rope_scaling') or {}
    # Early YaRN exports omit the arithmetic reference required by the NCP backend.
    overrides = None
    if 'numerical_reference' not in config and rope.get('rope_type') == 'yarn':
        overrides = {'numerical_reference': 'xtuner'}
    return PytorchEngineConfig(dtype='bfloat16', hf_overrides=overrides)


def main():
    parser = argparse.ArgumentParser(description='Generate text from a local NCP checkpoint.')
    parser.add_argument('checkpoint', type=Path, help='Directory containing the model weights and tokenizer.')
    parser.add_argument('prompt', nargs='?', default='The solar system consists of')
    args = parser.parse_args()

    backend = load_ncp_engine_config(args.checkpoint)
    with pipeline(str(args.checkpoint), backend_config=backend) as pipe:
        response = pipe(args.prompt, gen_config=GenerationConfig(max_new_tokens=64, do_sample=False),
                        do_preprocess=False)
        print(response.text)


if __name__ == '__main__':
    main()
