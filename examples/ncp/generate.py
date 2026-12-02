# Copyright (c) OpenMMLab. All rights reserved.
import argparse
from pathlib import Path

from lmdeploy import GenerationConfig, PytorchEngineConfig, pipeline


def main():
    parser = argparse.ArgumentParser(description='Generate text from a local NCP checkpoint.')
    parser.add_argument('checkpoint', type=Path, help='Directory containing the model weights and tokenizer.')
    parser.add_argument('prompt', nargs='?', default='The solar system consists of')
    args = parser.parse_args()

    backend = PytorchEngineConfig(dtype='bfloat16')
    with pipeline(str(args.checkpoint), backend_config=backend) as pipe:
        response = pipe(args.prompt, gen_config=GenerationConfig(max_new_tokens=512, do_sample=False),
                        do_preprocess=False)
        print(response.text)


if __name__ == '__main__':
    main()
