# Copyright (c) OpenMMLab. All rights reserved.
import asyncio
import functools
import logging
import os
import sys
import time
from contextlib import contextmanager
from dataclasses import dataclass
from logging import Logger, LogRecord

import torch
from transformers import PretrainedConfig

from lmdeploy._logging import AsyncLogHandler

logger_initialized = {}
# Put REQUEST between DEBUG(10) and INFO(20): INFO hides request
# payload logs, while REQUEST shows them together with normal INFO logs.
REQUEST_LOG_LEVEL = 15
logging.addLevelName(REQUEST_LOG_LEVEL, 'REQUEST')


class _ASNI_COLOR:
    BRIGHT_RED = '\033[91m'
    RED = '\033[31m'
    YELLOW = '\033[33m'
    WHITE = '\033[37m'
    GREEN = '\033[32m'


# copy from: https://github.com/termcolor/termcolor
@functools.cache
def can_colorize(*, no_color: bool | None = None, force_color: bool | None = None) -> bool:
    """Check env vars and for tty/dumb terminal."""
    import io
    if no_color is not None and no_color:
        return False
    if force_color is not None and force_color:
        return True

    # Then check env vars:
    if os.environ.get('ANSI_COLORS_DISABLED'):
        return False
    if os.environ.get('NO_COLOR'):
        return False
    if os.environ.get('FORCE_COLOR'):
        return True

    # Then check system:
    if os.environ.get('TERM') == 'dumb':
        return False
    if not hasattr(sys.stdout, 'fileno'):
        return False

    try:
        return os.isatty(sys.stdout.fileno())
    except io.UnsupportedOperation:
        return sys.stdout.isatty()


class ColorFormatter(logging.Formatter):

    _LEVELNAME_COLOR_MAP = dict(CRITICAL=_ASNI_COLOR.BRIGHT_RED,
                                ERROR=_ASNI_COLOR.RED,
                                WARN=_ASNI_COLOR.YELLOW,
                                WARNING=_ASNI_COLOR.YELLOW,
                                REQUEST=_ASNI_COLOR.WHITE,
                                INFO=_ASNI_COLOR.WHITE,
                                DEBUG=_ASNI_COLOR.GREEN)

    _RESET_COLOR = '\033[0m'

    def format(self, record: LogRecord):
        """format."""
        if not can_colorize():
            # windows does not support ASNI color
            return super().format(record)
        levelname = record.levelname
        level_color = self._LEVELNAME_COLOR_MAP.get(levelname, self._RESET_COLOR)
        levelname = f'{level_color}{levelname}{self._RESET_COLOR}'
        record.levelname = levelname
        return super().format(record)


class FilterDuplicateWarning(logging.Filter):
    """Filter the repeated warning message.

    Args:
        name (str): name of the filter.
    """

    def __init__(self, name: str = 'lmdeploy'):
        super().__init__(name)
        self.seen: set = set()

    def filter(self, record: LogRecord) -> bool:
        """Filter the repeated warning message.

        Args:
            record (LogRecord): The log record.

        Returns:
            bool: Whether to output the log record.
        """
        if record.levelno != logging.WARNING:
            return True

        if record.msg not in self.seen:
            self.seen.add(record.msg)
            return True
        return False


class ProcessContextFilter(logging.Filter):
    """Inject process context fields used by log formatter."""

    def __init__(self, name: str = 'lmdeploy'):
        super().__init__(name)

    def filter(self, record: LogRecord) -> bool:
        # `ppid` is not a builtin LogRecord attribute, inject it so logs from
        # parent api_server and child executor processes can be correlated.
        record.ppid = os.getppid()
        return True


_FORMAT = '%(asctime)s - %(name)s - %(levelname)s - %(filename)s:%(lineno)d' \
          ' - %(message)s'
_LOG_PID_ENABLED = os.getenv('LMDEPLOY_LOG_PID', '0').lower() in ('1', 'true', 'yes', 'on')
if _LOG_PID_ENABLED:
    _FORMAT = ('%(asctime)s - %(name)s - %(levelname)s - '
                '[pid=%(process)d ppid=%(ppid)d] - '
                '%(filename)s:%(lineno)d - %(message)s')

def get_logger(name: str | None = None,
               log_file: str | None = None,
               log_level: int = logging.INFO,
               file_mode: str = 'a',
               log_formatter: str = _FORMAT) -> Logger:
    """Initialize and get a logger by name.

    If the logger has not been initialized, this method will initialize the
    logger by adding one or two asynchronous handlers, otherwise the initialized
    logger will be directly returned. Each output has a bounded queue; slow or
    failed output may lose logs but never blocks the caller on output I/O.
    Args:
        name (str): Logger name.
        log_file (str | None): The log filename. If specified, an asynchronous
            file output will be added to the logger.
        log_level (int): The logger level.
        file_mode (str): The file mode used in opening log file.
            Defaults to 'a'.
        log_formatter (str): The logger output format.
    Returns:
        logging.Logger: The expected logger.
    """
    logger = logging.getLogger(name)
    if name in logger_initialized:
        return logger
    # handle hierarchical names
    # e.g., logger "a" is initialized, then logger "a.b" will skip the
    # initialization since it is a child of "a".
    for logger_name in logger_initialized:
        if name.startswith(logger_name):
            return logger

    # handle duplicate logs to the console
    for handler in logger.root.handlers:
        if type(handler) is logging.StreamHandler:
            handler.setLevel(logging.ERROR)

    stream_handler = AsyncLogHandler(stream=sys.stdout)
    handlers = [stream_handler]

    # set log_file from env
    log_file = log_file or os.getenv('LMDEPLOY_LOG_FILE')

    if log_file is not None:
        # Here, the default behaviour of the official logger is 'a'. Thus, we
        # provide an interface to change the file mode to the default
        # behaviour.
        file_handler = AsyncLogHandler(filename=log_file, mode=file_mode, error_handler=stream_handler)
        handlers.append(file_handler)

    formatter = ColorFormatter(log_formatter)
    for handler in handlers:
        handler.setFormatter(formatter)
        handler.setLevel(logging.DEBUG)
        handler.addFilter(FilterDuplicateWarning(name))
        if _LOG_PID_ENABLED:
            handler.addFilter(ProcessContextFilter(name))
        logger.addHandler(handler)

    logger.setLevel(log_level)
    logger.propagate = False
    logger_initialized[name] = True
    if log_file is not None:
        # Detect invalid paths during startup even before the first log record.
        # Configure both handlers first so the diagnostic uses the normal format.
        file_handler.start()

    return logger


def filter_suffix(response: str, suffixes: list[str] | None = None) -> str:
    """Filter response with suffixes.

    Args:
        response (str): generated response by LLMs.
        suffixes (str): a list of suffixes to be deleted.

    Return:
        str: a clean response.
    """
    if suffixes is None:
        return response
    for item in suffixes:
        if response.endswith(item):
            response = response[:len(response) - len(item)]
    return response


# TODO remove stop_word_offsets stuff and make it clean
def _stop_words(stop_words: list[int | str], tokenizer: object):
    """Return list of stop-words to numpy.ndarray."""
    import numpy as np
    if stop_words is None:
        return None
    assert isinstance(stop_words, list) and \
        all(isinstance(elem, (str, int)) for elem in stop_words), \
        f'stop_words must be a list but got {type(stop_words)}'
    stop_indexes = []
    for stop_word in stop_words:
        if isinstance(stop_word, str):
            stop_indexes += tokenizer.indexes_containing_token(stop_word)
        elif isinstance(stop_word, int):
            stop_indexes.append(stop_word)
    assert isinstance(stop_indexes, list) and all(isinstance(elem, int) for elem in stop_indexes), 'invalid stop_words'
    # each id in stop_indexes represents a stop word
    # refer to https://github.com/fauxpilot/fauxpilot/discussions/165 for
    # detailed explanation about fastertransformer's stop_indexes
    stop_word_offsets = range(1, len(stop_indexes) + 1)
    stop_words = np.array([[stop_indexes, stop_word_offsets]]).astype(np.int32)
    return stop_words


def get_hf_gen_cfg(path: str, trust_remote_code: bool = False):
    from transformers import GenerationConfig
    try:
        cfg = GenerationConfig.from_pretrained(path, trust_remote_code=trust_remote_code)
    except OSError:
        try:
            # Some checkpoints keep generation attributes such as EOS IDs only
            # in config.json.
            model_cfg, _ = PretrainedConfig.get_config_dict(path)
            if not model_cfg:
                return {}
            from lmdeploy.hf_configs import config_from_pretrained
            model_cfg = config_from_pretrained(path, trust_remote_code=trust_remote_code)
            cfg = GenerationConfig.from_model_config(model_cfg)
        except OSError:
            return {}
    return cfg.to_dict()


def get_model(pretrained_model_name_or_path: str, download_dir: str = None, revision: str = None, token: str = None):
    """Get model from a hub or cache S3 metadata for Run:ai streaming."""
    import os
    if pretrained_model_name_or_path.startswith('s3://'):
        if revision is not None:
            raise ValueError('S3 model paths do not support a Hugging Face revision.')
        configure_runai_streamer()
        return _get_runai_s3_model(pretrained_model_name_or_path, download_dir)

    if os.getenv('LMDEPLOY_USE_MODELSCOPE', 'False').lower() == 'true':
        from modelscope import snapshot_download
    elif os.getenv('LMDEPLOY_USE_OPENMIND_HUB', 'False').lower() == 'true':
        from openmind_hub import snapshot_download
    else:
        from huggingface_hub import snapshot_download

    download_kwargs = {}
    if download_dir is not None:
        download_kwargs['cache_dir'] = download_dir
    if revision is not None:
        download_kwargs['revision'] = revision
    if token is not None:
        download_kwargs['token'] = token

    model_path = snapshot_download(pretrained_model_name_or_path, ignore_patterns=['*.pth'], **download_kwargs)
    return model_path


# The marker identifies a metadata-only S3 cache and preserves its weight URI.
_RUNAI_SOURCE_FILE = '.lmdeploy_runai_source.json'
_RUNAI_METADATA_PATTERNS = ('*.json', '*.py', '*.txt', '*.model', '*.tiktoken', '*.jinja', '*.vocab')


def get_runai_s3_endpoint(env: dict | None = None) -> str | None:
    """Resolve the endpoint shared by Run:ai weights and S3 metadata."""
    env = os.environ if env is None else env
    return (env.get('RUNAI_STREAMER_S3_ENDPOINT') or env.get('AWS_ENDPOINT_URL_S3')
            or env.get('AWS_ENDPOINT_URL'))


def get_runai_s3_credentials():
    """Pass custom S3 endpoints to the Run:ai native reader."""
    endpoint = get_runai_s3_endpoint()
    if not endpoint:
        return None
    from runai_model_streamer_s3.credentials.credentials import S3Credentials

    region = os.getenv('AWS_DEFAULT_REGION') or os.getenv('AWS_REGION')
    return S3Credentials(endpoint=endpoint, region_name=region)


def configure_runai_streamer(extra_config: dict | None = None, env: dict | None = None) -> None:
    """Validate Run:ai options and scope a custom endpoint to S3 metadata."""
    import os

    env = os.environ if env is None else env

    config = {} if extra_config is None else extra_config
    if not isinstance(config, dict):
        raise ValueError('model_loader_extra_config must be a JSON object.')
    unknown = set(config) - {'distributed', 'concurrency', 'memory_limit'}
    if unknown:
        raise ValueError(f'Unknown Run:ai loader options: {sorted(unknown)}')
    distributed = config.get('distributed', False)
    if not isinstance(distributed, bool):
        raise ValueError('distributed must be a boolean.')
    concurrency = config.get('concurrency')
    if concurrency is not None and (isinstance(concurrency, bool) or not isinstance(concurrency, int)
                                    or concurrency <= 0):
        raise ValueError('concurrency must be a positive integer.')
    memory_limit = config.get('memory_limit')
    if memory_limit is not None and (isinstance(memory_limit, bool) or not isinstance(memory_limit, int)
                                     or memory_limit < -1):
        raise ValueError('memory_limit must be an integer >= -1.')

    if 'RUNAI_STREAMER_S3_ENDPOINT' in env:
        # pull_files uses boto3. Limit its endpoint override to S3, not STS.
        env['AWS_ENDPOINT_URL_S3'] = env['RUNAI_STREAMER_S3_ENDPOINT']


def _get_runai_metadata_signature(model_uri: str) -> str:
    """Fingerprint remote metadata without downloading checkpoint weights."""
    import fnmatch
    import hashlib
    import json
    from urllib.parse import urlsplit

    import boto3
    from botocore import UNSIGNED
    from botocore.config import Config

    parsed = urlsplit(model_uri)
    if parsed.scheme != 's3' or not parsed.netloc:
        raise ValueError(f'Invalid S3 model URI: {model_uri}')
    prefix = parsed.path.lstrip('/').rstrip('/')
    prefix = f'{prefix}/' if prefix else ''
    # Match the boto3 overrides used by Run:ai 0.17.0 pull_files().
    config = {}
    if os.getenv('RUNAI_STREAMER_S3_USE_VIRTUAL_ADDRESSING') == '0':
        config['s3'] = {'addressing_style': 'path'}
    if os.getenv('RUNAI_STREAMER_S3_UNSIGNED') == '1':
        config['signature_version'] = UNSIGNED
    client = boto3.client('s3', endpoint_url=get_runai_s3_endpoint(), config=Config(**config) if config else None)
    records = []
    continuation = None
    while True:
        request = {'Bucket': parsed.netloc, 'Prefix': prefix}
        if continuation is not None:
            request['ContinuationToken'] = continuation
        page = client.list_objects_v2(**request)
        for item in page.get('Contents', ()):
            relative = item['Key'][len(prefix):]
            basename = relative.rsplit('/', 1)[-1]
            if basename and any(fnmatch.fnmatchcase(basename, pattern) for pattern in _RUNAI_METADATA_PATTERNS):
                records.append((relative, item.get('ETag'), item.get('Size'),
                                item['LastModified'].isoformat() if item.get('LastModified') else None))
        if not page.get('IsTruncated'):
            break
        continuation = page['NextContinuationToken']
    if not records:
        raise FileNotFoundError(f'S3 model metadata was not found: {model_uri}')
    payload = json.dumps(sorted(records), separators=(',', ':'))
    return hashlib.sha256(payload.encode()).hexdigest()


def _get_runai_s3_model(model_uri: str, download_dir: str | None = None) -> str:
    """Cache only model metadata; keep the original S3 URI for weight
    loading."""
    import fcntl
    import hashlib
    import json
    import os
    import re
    import tempfile

    try:
        from runai_model_streamer import pull_files
    except ImportError as exc:
        raise ImportError('S3 model loading requires runai-model-streamer[s3]==0.17.0.') from exc

    cache_root = download_dir or os.getenv('LMDEPLOY_RUNAI_CACHE_DIR') or os.path.join(tempfile.gettempdir(),
                                                                                       'lmdeploy_runai')
    os.makedirs(cache_root, exist_ok=True)
    endpoint = get_runai_s3_endpoint()
    cache_key = hashlib.sha256(f'{endpoint or ""}\0{model_uri}'.encode()).hexdigest()
    metadata_signature = _get_runai_metadata_signature(model_uri)
    model_name = re.sub(r'[^A-Za-z0-9._-]', '-', model_uri.rstrip('/').rsplit('/', 1)[-1])[:64]
    model_dir = os.path.join(cache_root, f's3-{cache_key[:16]}-{metadata_signature}-{model_name}')
    with open(model_dir + '.lock', 'a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if os.path.isdir(model_dir):
            if (get_runai_model_uri(model_dir) != model_uri
                    or not os.path.isfile(os.path.join(model_dir, 'config.json'))):
                raise RuntimeError(f'Incomplete Run:ai metadata cache: {model_dir}')
            return model_dir
        # Publish a complete metadata snapshot in one rename. A failed download
        # leaves no partial model directory and never removes a pre-existing one.
        with tempfile.TemporaryDirectory(prefix='lmdeploy_runai_', dir=cache_root) as staging:
            # Run:ai Model Streamer 0.17.0 pull_files accepts allow_pattern.
            pull_files(model_uri, staging, allow_pattern=list(_RUNAI_METADATA_PATTERNS))
            if not os.path.isfile(os.path.join(staging, 'config.json')):
                raise FileNotFoundError(f'S3 model metadata is missing config.json: {model_uri}')
            if _get_runai_metadata_signature(model_uri) != metadata_signature:
                raise RuntimeError(f'S3 model metadata changed during download; retry: {model_uri}')
            with open(os.path.join(staging, _RUNAI_SOURCE_FILE), 'w', encoding='utf-8') as f:
                json.dump({'model_uri': model_uri, 's3_endpoint': endpoint,
                           'metadata_signature': metadata_signature}, f)
            os.rename(staging, model_dir)
    return model_dir


def get_runai_model_uri(model_dir: str) -> str | None:
    """Return the S3 weight source recorded by get_model, if any."""
    import json
    import os

    source_file = os.path.join(model_dir, _RUNAI_SOURCE_FILE)
    if not os.path.isfile(source_file):
        return None
    try:
        with open(source_file, encoding='utf-8') as f:
            data = json.load(f)
    except json.JSONDecodeError as exc:
        raise ValueError(f'Invalid Run:ai model URI marker: {source_file}') from exc
    model_uri = data.get('model_uri') if isinstance(data, dict) else None
    if not isinstance(model_uri, str) or not model_uri.startswith('s3://'):
        raise ValueError(f'Invalid Run:ai model URI in {source_file}')
    if 's3_endpoint' not in data:
        raise ValueError(f'Run:ai metadata cache has no recorded S3 endpoint: {model_dir}. '
                         f'Pass {model_uri} to prepare metadata for the current endpoint.')
    if data['s3_endpoint'] != get_runai_s3_endpoint():
        raise ValueError(f'Run:ai metadata cache belongs to a different S3 endpoint: {model_dir}. '
                         f'Pass {model_uri} to prepare metadata for the current endpoint.')
    return model_uri


def is_runai_model(model_path: str) -> bool:
    """Return whether a path is an S3 URI or its metadata cache."""
    model_path = os.fsdecode(model_path)
    return model_path.startswith('s3://') or get_runai_model_uri(model_path) is not None


def logging_timer(op_name: str, logger: Logger, level: int = logging.DEBUG):
    """Logging timer."""

    @contextmanager
    def __timer():
        """timer."""
        start = time.perf_counter()
        yield
        end = time.perf_counter()
        duration = (end - start) * 1000
        logger.log(level, f'<{op_name}> take time: {duration:.2f} ms')

    def __inner(func):
        """inner."""

        @functools.wraps(func)
        def __func_warpper(*args, **kwargs):
            """Func warpper."""
            if logger.level > level:
                return func(*args, **kwargs)
            with __timer():
                return func(*args, **kwargs)

        @functools.wraps(func)
        def __async_warpper(*args, **kwargs):
            """Async warpper."""

            async def __tmp():
                if logger.level > level:
                    return (await func(*args, **kwargs))
                with __timer():
                    return (await func(*args, **kwargs))

            return __tmp()

        if asyncio.iscoroutinefunction(func):
            return __async_warpper
        else:
            return __func_warpper

    return __inner


# modified from https://github.com/vllm-project/vllm/blob/0650e5935b0f6af35fb2acf71769982c47b804d7/vllm/config.py#L1082-L1150  # noqa
def _get_and_verify_max_len(
    hf_config: PretrainedConfig,
    max_model_len: int | None,
) -> int:
    """Get and verify the model's maximum length."""

    # vl configs hide session-len inside llm configs
    llm_keys = ['language_config', 'llm_config', 'text_config']
    for key in llm_keys:
        hf_config = getattr(hf_config, key, hf_config)

    # for qwen3-omni thinker
    if hasattr(hf_config, 'thinker_config'):
        hf_config = hf_config.thinker_config.text_config

    logger = get_logger('lmdeploy')
    derived_max_model_len = float('inf')
    possible_keys = [
        # OPT
        'max_position_embeddings',
        # GPT-2
        'n_positions',
        # MPT
        'max_seq_len',
        # ChatGLM2
        'seq_length',
        # Command-R
        'model_max_length',
        # Others
        'max_sequence_length',
        'max_seq_length',
        'seq_len',
    ]
    max_len_key = None
    for key in possible_keys:
        max_len = None
        if hasattr(hf_config, key):
            max_len = getattr(hf_config, key)
        elif key in hf_config:
            max_len = hf_config[key]
        if max_len is not None:
            max_len_key = key if max_len < derived_max_model_len \
                else max_len_key
            derived_max_model_len = min(derived_max_model_len, max_len)
    if derived_max_model_len == float('inf'):
        if max_model_len is not None:
            # If max_model_len is specified, we use it.
            return max_model_len

        default_max_len = 2048
        logger.warning("The model's config.json does not contain any of the following "
                       'keys to determine the original maximum length of the model: '
                       f"{possible_keys}. Assuming the model's maximum length is "
                       f'{default_max_len}.')
        derived_max_model_len = default_max_len

    if max_model_len is None:
        max_model_len = int(derived_max_model_len)
    elif max_model_len > derived_max_model_len:
        # Some models might have a separate key for specifying model_max_length
        # that will be bigger than derived_max_model_len. We compare user input
        # with model_max_length and allow this override when it's smaller.
        model_max_length = getattr(hf_config, 'model_max_length', None)
        if model_max_length is not None and max_model_len <= model_max_length:
            pass
        else:
            logger.warning(f'User-specified max_model_len ({max_model_len}) is greater '
                           'than the derived max_model_len '
                           f'({max_len_key}={derived_max_model_len} or model_max_length='
                           f"{model_max_length} in model's config.json).")
    return int(max_model_len)


def get_max_batch_size(device_type: str):
    """Get the max inference batch size for LLM models according to the device
    type.

    Args:
        device_type (str): the type of device
    """
    assert device_type in ['cuda', 'ascend', 'maca', 'camb']
    if device_type == 'cuda':
        max_batch_size_map = {'a100': 384, 'a800': 384, 'h100': 1024, 'h800': 1024, 'l20y': 1024, 'h200': 1024}
        import torch
        device_name = torch.cuda.get_device_name(0).lower()
        for name, size in max_batch_size_map.items():
            if name in device_name:
                return size
        # for devices that are not in `max_batch_size_map`, set
        # the max_batch_size 128
        return 128
    elif device_type == 'ascend':
        return 256
    elif device_type == 'maca':
        return 256
    elif device_type == 'camb':
        return 256


def is_bf16_supported(device_type: str = 'cuda'):
    """Check if device support bfloat16.

    Args:
        device_type (str): the type of device
    """

    if device_type in ['cuda', 'auto']:
        import torch
        if torch.version.hip is not None:
            # ROCm builds set torch.version.cuda to None. Use the PyTorch check.
            return torch.cuda.is_bf16_supported()
        device = torch.cuda.current_device()

        # Check for CUDA version and device compute capability.
        # This is a fast way to check for it.
        cuda_version = torch.version.cuda
        if (cuda_version is not None and int(cuda_version.split('.')[0]) >= 11
                and torch.cuda.get_device_properties(device).major >= 8):
            return True
        else:
            return False
    elif device_type == 'ascend':
        # The following API doesn't work somehow in multi-npu devices. Due to
        # the `ascend910` device's capability to support bfloat16, we are
        # returning true as a workaround
        return True
        # import torch_npu
        # device_name = torch_npu.npu.get_device_name(0)[:10]
        # device_name = device_name.lower()
        # if device_name.startwith('ascend910'):
        #     return True
        # else:
        #     return False
    elif device_type == 'maca':
        return True
    elif device_type == 'camb':
        return True
    elif device_type == 'rocm':
        return True
    else:
        return False


def try_import_deeplink(device_type: str):
    if device_type == 'npu':
        device_type = 'ascend'
    if device_type == 'ascend':
        from lmdeploy.pytorch.backends.ascend.runtime import initialize
        initialize()
        return
    deeplink_device_type_list = [
        'maca',
        'camb',
    ]
    if device_type in deeplink_device_type_list:
        try:
            import dlinfer.framework.lmdeploy_ext  # noqa: F401
        except Exception as e:
            logger = get_logger('lmdeploy')
            logger.error(f'{type(e).__name__}: {e}')
            exit(1)


ALLOW_PICKLE_UPDATE_PARAMS_ENV = 'LMDEPLOY_ALLOW_PICKLE_UPDATE_PARAMS'


def is_pickle_serialized_named_tensors(payload: object, load_format: str | None = None) -> bool:
    """Return whether ``payload`` is a pickle blob historically used by
    update_params.

    ``load_format='safetensors'`` is never treated as pickle, even when the wire type is a
    base64 string or a list of per-rank strings. HTTP ``/update_weights`` rejects pickle
    unless ``LMDEPLOY_ALLOW_PICKLE_UPDATE_PARAMS=1`` (trusted same-node XTuner IPC). Engine
    pickle loads always require that env var.
    """
    if load_format == 'safetensors':
        return False
    if isinstance(payload, str):
        return True
    if isinstance(payload, (list, tuple)) and payload and isinstance(payload[0], str):
        return True
    return False


def allow_pickle_update_params() -> bool:
    """Whether pickle payloads may be loaded for trusted local IPC.

    When True, HTTP ``/update_weights`` forwards pickle blobs to the engine so same-node
    XTuner CUDA IPC (``serialize_state_dict`` / FlattenedTensorBucket) keeps working. The
    HTTP handler still does not call ``pickle.loads``; the engine does after this check.
    Default remains off so untrusted public clients cannot reach pickle deserialization.
    """
    return os.environ.get(ALLOW_PICKLE_UPDATE_PARAMS_ENV, '0') == '1'


def load_pickled_serialized_named_tensors(serialized_data: str):
    """Deserialize a pickle update_params blob.

    This is disabled by default. Callers must only use it for trusted in-process / same-node
    IPC after ``allow_pickle_update_params()`` is True. HTTP ``/update_weights`` may forward
    pickle blobs when that env var is set, but must not call this itself.
    """
    if not allow_pickle_update_params():
        raise ValueError('Pickled serialized_named_tensors is disabled by default. '
                         'Pass structured tensors or load_format="safetensors", or set '
                         f'{ALLOW_PICKLE_UPDATE_PARAMS_ENV}=1 only for trusted local IPC.')
    from multiprocessing.reduction import ForkingPickler

    import pybase64
    return ForkingPickler.loads(pybase64.b64decode(serialized_data))


def _prepare_cpu_tensors_for_safetensors(state_dict: dict) -> dict:
    """Move named tensors to contiguous CPU storage, cloning overlapping views.

    ``.detach().contiguous().cpu()`` is a no-op for CPU tensors and preserves shared
    storage. Qwen3-style tied embed / LM-head weights then make ``safetensors.save``
    raise ``RuntimeError``. Clone any tensor whose storage was already seen so each
    key owns unique bytes while values stay equal.
    """
    cpu_tensors = {}
    seen_storage_ptrs: set[int] = set()
    for name, tensor in state_dict.items():
        cpu = tensor.detach().contiguous().cpu()
        if cpu.numel() == 0:
            cpu_tensors[name] = cpu
            continue
        storage_ptr = cpu.untyped_storage().data_ptr()
        if storage_ptr in seen_storage_ptrs:
            cpu = cpu.clone()
        else:
            seen_storage_ptrs.add(storage_ptr)
        cpu_tensors[name] = cpu
    return cpu_tensors


def serialize_named_tensors_safetensors(state_dict: dict) -> str:
    """Serialize named tensors to a base64 safetensors string for HTTP
    ``/update_weights``.

    Args:
        state_dict (dict[str, torch.Tensor]): named tensors to serialize.
    Returns:
        str: base64-encoded safetensors bytes, safe to send as ``serialized_named_tensors``
        with ``load_format='safetensors'``.
    """
    import pybase64
    from safetensors.torch import save
    cpu_tensors = _prepare_cpu_tensors_for_safetensors(state_dict)
    return pybase64.b64encode(save(cpu_tensors)).decode('utf-8')


def load_safetensors_serialized_named_tensors(serialized_data: str) -> dict[str, torch.Tensor]:
    """Deserialize a base64 safetensors blob used by ``/update_weights``."""
    import pybase64
    from safetensors.torch import load
    if not isinstance(serialized_data, str):
        raise TypeError('load_format="safetensors" requires a base64 string payload.')
    return load(pybase64.b64decode(serialized_data))


def coerce_update_params_tensor(value: object) -> torch.Tensor:
    """Build a tensor from an in-memory Tensor or a JSON-safe spec.

    A spec is ``{'dtype': 'float16', 'shape': [...], 'data': '<base64 bytes>'}``. Callables and
    pickle reduce tuples are rejected.
    """
    if isinstance(value, torch.Tensor):
        return value
    if isinstance(value, dict):
        dtype_name = value.get('dtype')
        shape = value.get('shape')
        data = value.get('data')
        if not isinstance(dtype_name, str) or shape is None or not isinstance(data, str):
            raise TypeError('structured tensor spec must use JSON-safe {dtype, shape, data} fields')
        if dtype_name.startswith('torch.'):
            dtype_name = dtype_name[len('torch.'):]
        dtype = getattr(torch, dtype_name, None)
        if not isinstance(dtype, torch.dtype):
            raise TypeError(f'unsupported dtype {dtype_name!r}')
        try:
            shape_tuple = tuple(int(dim) for dim in shape)
        except (TypeError, ValueError) as exc:
            raise TypeError(f'invalid tensor shape {shape!r}') from exc
        import pybase64
        raw = pybase64.b64decode(data)
        numel = 1
        for dim in shape_tuple:
            numel *= dim
        expected_nbytes = dtype.itemsize * numel
        if len(raw) != expected_nbytes:
            raise ValueError(f'tensor byte length {len(raw)} does not match shape {shape_tuple} '
                             f'and dtype {dtype}')
        if numel == 0:
            return torch.empty(shape_tuple, dtype=dtype)
        tensor = torch.frombuffer(bytearray(raw), dtype=dtype)
        return tensor.reshape(shape_tuple).contiguous().clone()
    raise TypeError('serialized_named_tensors values must be tensors or {dtype, shape, data} specs')


def serialize_state_dict(state_dict: dict) -> str:
    """Serialize state dict to str.

    The consumer should use it on same node. As the producer and consumer may
    have different GPU visibility, we use reduce_tensor instead of ForkingPickler.dumps
    to fix the device_id when loading the serialized tensor.

    HTTP ``POST /update_weights`` rejects this encoding unless
    ``LMDEPLOY_ALLOW_PICKLE_UPDATE_PARAMS=1`` is set on the server (trusted same-node XTuner
    CUDA IPC). Untrusted clients should use :func:`serialize_named_tensors_safetensors`
    with ``load_format='safetensors'``.

    Args:
        state_dict (dict[str, torch.Tensor]): state dict to serialize.
    Returns:
        str: serialized state dict.
    """
    from io import BytesIO
    from multiprocessing.reduction import ForkingPickler

    import pybase64
    from torch.multiprocessing.reductions import reduce_tensor

    # flattened_tensor
    if 'metadata' in state_dict:
        data = state_dict
        if 'flattened_tensor' in data and isinstance(data['flattened_tensor'], torch.Tensor):
            data['flattened_tensor'] = reduce_tensor(state_dict['flattened_tensor'])
    else:
        data = [(k, reduce_tensor(v)) for k, v in state_dict.items()]

    buf = BytesIO()
    ForkingPickler(buf).dump(data)
    buf.seek(0)
    return pybase64.b64encode(buf.read()).decode('utf-8')


def is_deep_ep_installed():
    try:
        import deep_ep  # noqa: F401
    except Exception:
        return False
    return True


def is_deep_gemm_installed():
    try:
        import deep_gemm  # noqa: F401
    except Exception:
        return False
    return True


# from https://github.com/sgl-project/sglang/blob/main/python/sglang/srt/weight_sync/tensor_bucket.py


@dataclass
class FlattenedTensorMetadata:
    """Metadata for flatten bucket tensor."""
    name: str
    shape: torch.Size
    dtype: torch.dtype
    start_idx: int
    end_idx: int
    numel: int


class FlattenedTensorBucket:
    """Pack multiple flattened tensor into one to transfer efficiently."""

    def __init__(
        self,
        named_tensors: list[tuple[str, torch.Tensor]] | None = None,
        flattened_tensor: torch.Tensor = None,
        metadata: list[FlattenedTensorMetadata] | None = None,
    ):
        """Initialize a tensor bucket from a list of named tensors or from pre-
        flattened data.

        Args:
            named_tensors: List of (name, tensor) tuples (for creating new bucket)
            flattened_tensor: Pre-flattened tensor (for reconstruction)
            metadata: Pre-computed metadata (for reconstruction)
        """
        if named_tensors is not None:
            num_tensors = len(named_tensors)
            self.metadata = [None] * num_tensors
            self.flattened_tensor = [None] * num_tensors
            flattened_tensor_list = [None] * num_tensors
            if num_tensors > 0:
                if num_tensors > 1:
                    dtypes = [t.dtype for _, t in named_tensors]
                    if not all([d == dtypes[0] for d in dtypes[1:]]):
                        raise ValueError(f'All tensors should have same dtype, but given {dtypes}')

                current_idx = 0
                for idx, (name, tensor) in enumerate(named_tensors):
                    flattened_tensor_list[idx] = tensor.flatten()
                    numel = tensor.numel()
                    self.metadata[idx] = FlattenedTensorMetadata(name=name,
                                                                 shape=tensor.shape,
                                                                 dtype=tensor.dtype,
                                                                 start_idx=current_idx,
                                                                 end_idx=current_idx + numel,
                                                                 numel=numel)
                    current_idx += numel
                if flattened_tensor is None:
                    self.flattened_tensor = torch.cat(flattened_tensor_list, dim=0)
                else:
                    # Validate user-provided preallocated buffer
                    if flattened_tensor.dim() != 1:
                        raise ValueError(
                            f'flattened_tensor must be a 1-D tensor, but got shape {tuple(flattened_tensor.shape)}')
                    if flattened_tensor.numel() < current_idx:
                        raise ValueError('Provided flattened tensor numel is smaller than required numel: '
                                         f'{flattened_tensor.numel()} < {current_idx}')
                    # Validate dtype and device compatibility with source tensors
                    reference_tensor = named_tensors[0][1]
                    if flattened_tensor.dtype != reference_tensor.dtype:
                        raise ValueError(f'flattened_tensor dtype {flattened_tensor.dtype} does not match source '
                                         f'tensors dtype {reference_tensor.dtype}')
                    if flattened_tensor.device != reference_tensor.device:
                        raise ValueError(f'flattened_tensor device {flattened_tensor.device} does not match source '
                                         f'tensors device {reference_tensor.device}')
                    if not flattened_tensor.is_contiguous():
                        raise ValueError('flattened_tensor must be contiguous')
                    total_numel = sum(t.numel() for t in flattened_tensor_list)
                    if total_numel != current_idx:
                        raise ValueError('Mismatch between computed and expected flattened size: '
                                         f'{total_numel} != {current_idx}')
                    torch.cat(flattened_tensor_list, dim=0, out=flattened_tensor[:current_idx])
                    self.flattened_tensor = flattened_tensor
        else:
            if flattened_tensor is None or metadata is None:
                raise ValueError('Must provide either named_tensors or both flattened_tensor and metadata')
            self.metadata = metadata
            self.flattened_tensor = flattened_tensor

    def get_flattened_tensor(self) -> torch.Tensor:
        """Get the flattened tensor containing multiple tensors."""
        return self.flattened_tensor

    def get_metadata(self) -> list[FlattenedTensorMetadata]:
        """Get all metadatas for all tensors in the bucket."""
        return self.metadata

    def reconstruct_tensors(self) -> list[tuple[str, torch.Tensor]]:
        """Reconstruct original tensors."""
        # preallocate the result list
        reconstructed = [None] * len(self.metadata)

        for i, meta in enumerate(self.metadata):
            tensor = self.flattened_tensor[meta.start_idx:meta.end_idx].reshape(meta.shape)

            # batch dtype conversion (if needed)
            if tensor.dtype != meta.dtype:
                tensor = tensor.to(meta.dtype)

            reconstructed[i] = (meta.name, tensor)

        return reconstructed


# Copied from Xtuner to allow creating a NCCL process group that is
# NOT a subgroup of the current default world.
# https://github.com/InternLM/xtuner/blob/main/xtuner/v1/rl/trainer/update_weighter.py#L491
def init_custom_process_group(backend=None,
                              init_method=None,
                              timeout=None,
                              world_size: int = -1,
                              rank: int = -1,
                              store=None,
                              group_name: str | None = None,
                              pg_options=None):
    from packaging.version import parse as parse_version
    from torch.distributed.distributed_c10d import (
        Backend,
        PrefixStore,
        _new_process_group_helper,
        _world,
        default_pg_timeout,
        rendezvous,
    )

    assert (store is None) or (init_method is None), 'Cannot specify both init_method and store.'
    if store is not None:
        assert world_size > 0, 'world_size must be positive if using store'
        assert rank >= 0, 'rank must be non-negative if using store'
    elif init_method is None:
        init_method = 'env://'

    backend = Backend(backend) if backend else Backend('undefined')
    if timeout is None:
        timeout = default_pg_timeout

    if store is None:
        rendezvous_iterator = rendezvous(init_method, rank, world_size, timeout=timeout)
        store, rank, world_size = next(rendezvous_iterator)
        store.set_timeout(timeout)
        if group_name is not None:
            store = PrefixStore(group_name, store)

    # PyTorch >= 2.6 renamed pg_options -> backend_options.
    pg_options_param_name = 'backend_options' if parse_version(torch.__version__) >= parse_version('2.6') else \
        'pg_options'
    pg, _ = _new_process_group_helper(
        world_size,
        rank,
        [],
        backend,
        store,
        group_name=group_name,
        **{pg_options_param_name: pg_options},
        timeout=timeout,
    )
    _world.pg_group_ranks[pg] = {i: i for i in range(world_size)}
    return pg
