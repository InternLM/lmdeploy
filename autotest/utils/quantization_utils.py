import os
import shlex
import subprocess
from subprocess import PIPE

from utils.config_utils import get_model_path_from_config, get_model_work_path


def quantization(config,
                 quantization_model_name,
                 origin_model_name,
                 quantization_type: str = 'awq',
                 cuda_prefix: str = 'CUDA_VISIBLE_DEVICES=0',
                 output_dir: str | None = None):
    model_path = output_dir or get_model_work_path(config)
    log_path = config.get('log_path')
    origin_model_path = get_model_path_from_config(config, origin_model_name)
    quantization_model_path = os.path.join(model_path, quantization_model_name)
    quantization_log = os.path.join(
        log_path, '_'.join(['quantization', quantization_type,
                            quantization_model_name.split('/')[1]]) + '.log')

    origin_arg = shlex.quote(origin_model_path)
    output_arg = shlex.quote(quantization_model_path)
    if quantization_type == 'awq':
        quantization_cmd = ' '.join(
            ['lmdeploy lite auto_awq', origin_arg, '--work-dir', output_arg])
    elif quantization_type == 'gptq':
        quantization_cmd = ' '.join(
            ['lmdeploy lite auto_gptq', origin_arg, '--work-dir', output_arg])
    elif quantization_type == 'w8a8':
        quantization_cmd = ' '.join(
            ['lmdeploy lite smooth_quant', origin_arg, '--work-dir', output_arg])
    else:
        return False, 'quantization type should in [awq, gptq, w8a8], \
            now the type is ' + quantization_type

    # Add device option if specified in environment
    device = os.environ.get('DEVICE', '')
    if device == 'ascend':
        quantization_cmd += ' --device npu '

    if cuda_prefix is not None:
        quantization_cmd = ' '.join([cuda_prefix, quantization_cmd])

    if 'llama-3' in origin_model_name.lower():
        quantization_cmd += ' --search-scale'

    if quantization_type == 'gptq' or str(config.get('env_tag')) == '3090' or str(config.get('env_tag')) == '5080':
        quantization_cmd += ' --batch-size 8'
    else:
        quantization_cmd += ' --batch-size 32'

    quantization_cmd += ' --trust-remote-code'

    with open(quantization_log, 'w') as f:
        # remove existing folder
        subprocess.run(['rm', '-rf', '--', quantization_model_path],
                       stdout=f,
                       stderr=f,
                       check=True,
                       text=True,
                       encoding='utf-8')

        f.writelines('reproduce command quantization_cmd: ' + quantization_cmd + '\n')
        print('reproduce command quantization_cmd: ' + quantization_cmd)
        # quantization
        quantizationRes = subprocess.run([quantization_cmd],
                                         stdout=f,
                                         stderr=PIPE,
                                         shell=True,
                                         text=True,
                                         encoding='utf-8',
                                         errors='replace')
        f.writelines(quantizationRes.stderr)
        result = quantizationRes.returncode == 0

    return result, quantizationRes.stderr
