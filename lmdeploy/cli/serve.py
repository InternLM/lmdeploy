# Copyright (c) OpenMMLab. All rights reserved.
import json

from lmdeploy.pytorch.disagg.config import EngineRole, MigrationBackend
from lmdeploy.utils import configure_runai_streamer, get_max_batch_size, is_runai_model

from .cli import CLI
from .utils import (
    ArgumentHelper,
    DefaultsAndTypesHelpFormatter,
    get_chat_template,
    get_lora_adapters,
    get_speculative_config,
)


def validate_runai_cli_model(args) -> bool:
    """Reject unsupported loader/backend combinations before model download."""
    is_s3_model = is_runai_model(args.model_path)
    if args.load_format == 'runai_streamer' and not is_s3_model:
        raise ValueError('--load-format runai_streamer currently requires an s3:// model path.')
    if args.model_loader_extra_config is not None and not is_s3_model:
        raise ValueError('--model-loader-extra-config requires an s3:// model path.')
    if is_s3_model and args.backend == 'turbomind':
        raise ValueError('S3 model paths are supported only by the PyTorch engine; remove --backend turbomind.')
    return is_s3_model


class SubCliServe:
    """Serve LLMs and interact on terminal."""
    _help = 'Serve LLMs with openai API'
    _desc = _help
    parser = CLI.subparsers.add_parser(
        'serve',
        help=_help,
        description=_desc,
    )
    subparsers = parser.add_subparsers(title='Commands', description='This group has the following commands:')

    @staticmethod
    def add_parser_api_server():
        """Add parser for api_server command."""
        parser = SubCliServe.subparsers.add_parser('api_server',
                                                   formatter_class=DefaultsAndTypesHelpFormatter,
                                                   description=SubCliServe.api_server.__doc__,
                                                   help=SubCliServe.api_server.__doc__)
        parser.set_defaults(run=SubCliServe.api_server)
        parser.add_argument('model_path',
                            type=str,
                            help='The path of a model. it could be one of the following '
                            'options: - i) a local directory path of a turbomind model'
                            ' which is converted by `lmdeploy convert` command or '
                            'download from ii) and iii). - ii) the model_id of a '
                            'lmdeploy-quantized model hosted inside a model repo on '
                            'huggingface.co, such as "lmdeploy/llama2-chat-70b-4bit",'
                            ' etc. - iii) the model_id of a model hosted inside a model'
                            ' repo on huggingface.co, such as "internlm/internlm2_5-7b-chat",'
                            ' "internlm/Intern-S2-Preview" and so on')
        parser.add_argument('--server-name', type=str, default='0.0.0.0', help='Host ip for serving')
        parser.add_argument('--server-port',
                            type=int,
                            default=None,
                            help='Server port. Effective default is 23333 when unset. '
                            'In DP mode with --proxy-url, ports are auto-selected unless '
                            'this flag is explicitly set.')
        parser.add_argument('--monitoring-port',
                            type=int,
                            default=None,
                            help='Optional dedicated port for /health and /metrics on a separate thread. '
                            'In PyTorch DP mode, each local rank uses this port plus its local rank index.')
        parser.add_argument('--management-api-mode',
                            choices=['auto', 'separate-port', 'off'],
                            default='auto',
                            help='Placement of management endpoints (weight updates, sleep/wakeup, terminate, '
                            'distserve control plane). auto keeps them on the main port with the '
                            'loopback-or-bearer gate; separate-port moves them to a dedicated listener '
                            '(hard isolation); off does not mount them at all.')
        parser.add_argument('--management-key',
                            type=str,
                            nargs='*',
                            default=None,
                            help='Bearer tokens for management endpoints, required for non-loopback clients '
                            '(space or comma separated). --api-keys are also accepted.')
        parser.add_argument('--management-api-host',
                            type=str,
                            default='127.0.0.1',
                            help='Bind host of the management listener (separate-port mode only). '
                            'Loopback default keeps same-host RL clients working; set an intranet IP for '
                            'cross-node PD control plane.')
        parser.add_argument('--management-api-port',
                            type=int,
                            default=None,
                            help='Port of the management listener. Required for separate-port mode; '
                            'must differ from server-port and monitoring-port.')
        parser.add_argument('--allow-insecure-management',
                            action='store_true',
                            help='Restore legacy behavior: management endpoints reachable remotely without '
                            'authentication. The server logs a warning at startup.')
        parser.add_argument('--allow-origins',
                            nargs='+',
                            type=str,
                            default=['*'],
                            help='A list of allowed origins for cors')
        parser.add_argument('--allow-credentials', action='store_true', help='Whether to allow credentials for cors')
        parser.add_argument('--allow-methods',
                            nargs='+',
                            type=str,
                            default=['*'],
                            help='A list of allowed http methods for cors')
        parser.add_argument('--allow-headers',
                            nargs='+',
                            type=str,
                            default=['*'],
                            help='A list of allowed http headers for cors')
        parser.add_argument('--proxy-url', type=str, default=None,
                            help='The LMDeploy Router URL for API server registration.')
        parser.add_argument('--max-concurrent-requests',
                            type=int,
                            default=None,
                            help='This refers to the number of concurrent requests that '
                            'the server can handle. The server is designed to process the '
                            'engine’s tasks once the maximum number of concurrent requests is '
                            'reached, regardless of any additional requests sent by clients '
                            'concurrently during that time. Default to None.')
        parser.add_argument('--allowed-media-domains',
                            nargs='+',
                            type=str,
                            default=None,
                            help='Exact hostnames allowed for HTTP(S) media URLs.')
        parser.add_argument('--task',
                            choices=['intern-decision'],
                            default=None,
                            help='Enable Intern-Decision scoring on the PyTorch backend. '
                            'Resolve calibration from an explicit override, checkpoint metadata, '
                            'or a known model path; otherwise fail startup.')
        parser.add_argument('--decision-temperature',
                            type=float,
                            default=None,
                            help='Finite positive decision calibration temperature. Requires --task intern-decision '
                            'and overrides checkpoint metadata and known model-path calibration.')
        # common args
        ArgumentHelper.backend(parser)
        ArgumentHelper.log_level(parser)
        ArgumentHelper.api_keys(parser)
        ArgumentHelper.ssl(parser)
        ArgumentHelper.model_name(parser)
        ArgumentHelper.max_log_len(parser)
        ArgumentHelper.disable_fastapi_docs(parser)
        ArgumentHelper.allow_terminate_by_client(parser)
        ArgumentHelper.enable_abort_handling(parser)
        ArgumentHelper.trust_remote_code(parser)
        # chat template args
        ArgumentHelper.chat_template(parser)

        # parsers
        ArgumentHelper.tool_call_parser(parser)
        ArgumentHelper.reasoning_parser(parser)

        # model args
        ArgumentHelper.revision(parser)
        ArgumentHelper.download_dir(parser)
        ArgumentHelper.generation_config(parser)

        # pytorch engine args
        pt_group = parser.add_argument_group('PyTorch engine arguments')
        pt_group.add_argument('--load-format', choices=['auto', 'runai_streamer'], default='auto',
                              help='auto loads local weights from disk and selects Run:ai for S3 paths; '
                              'runai_streamer requires an S3 safetensors model.')
        pt_group.add_argument('--model-loader-extra-config', type=json.loads, default=None,
                              help='Run:ai options: concurrency, memory_limit (JSON object). '
                              'distributed=true uses Run:ai GPU rank sharing.')

        ArgumentHelper.adapters(pt_group)
        ArgumentHelper.device(pt_group)
        ArgumentHelper.eager_mode(pt_group)
        ArgumentHelper.empty_init(pt_group)
        ArgumentHelper.logprobs_mode(pt_group)
        ArgumentHelper.dllm_block_length(pt_group)
        ArgumentHelper.dllm_unmasking_strategy(pt_group)
        ArgumentHelper.dllm_denoising_steps(pt_group)
        ArgumentHelper.dllm_confidence_threshold(pt_group)
        ArgumentHelper.enable_return_routed_experts(pt_group)
        ArgumentHelper.enable_deterministic(pt_group)
        ArgumentHelper.distributed_executor_backend(pt_group)
        ArgumentHelper.kernel_block_size(pt_group)
        ArgumentHelper.prefix_cache_state_budget(pt_group)
        ArgumentHelper.swa_recovery(pt_group)
        ArgumentHelper.prefix_cache_decode_state_interval(pt_group)
        ArgumentHelper.prefix_cache_decode_save_first(pt_group)
        ArgumentHelper.prefix_cache_decode_store_last_only(pt_group)
        ArgumentHelper.prefill_save_alignment(pt_group)
        ArgumentHelper.prefill_save_last_only(pt_group)
        ArgumentHelper.mooncake_state_save_slots(pt_group)
        ArgumentHelper.enable_replayssm(pt_group)
        ArgumentHelper.replayssm_buffer_len(pt_group)

        # common engine args
        language_model_only = ArgumentHelper.language_model_only(pt_group)
        dtype_act = ArgumentHelper.dtype(pt_group)
        tp_act = ArgumentHelper.tp(pt_group)
        session_len_act = ArgumentHelper.session_len(pt_group)
        max_batch_size_act = ArgumentHelper.max_batch_size(pt_group)
        cache_max_entry_act = ArgumentHelper.cache_max_entry_count(pt_group)
        ArgumentHelper.num_gpu_blocks(pt_group)
        cache_block_seq_len_act = ArgumentHelper.cache_block_seq_len(pt_group)
        prefix_caching_act = ArgumentHelper.enable_prefix_caching(pt_group)
        max_prefill_token_num_act = ArgumentHelper.max_prefill_token_num(pt_group)
        quant_policy = ArgumentHelper.quant_policy(pt_group)
        model_format = ArgumentHelper.model_format(pt_group)
        hf_overrides = ArgumentHelper.hf_overrides(pt_group)
        disable_metrics = ArgumentHelper.disable_metrics(pt_group)
        dp = ArgumentHelper.dp(pt_group)
        ep_act = ArgumentHelper.ep(pt_group)
        ArgumentHelper.dcp(pt_group)
        ArgumentHelper.enable_microbatch(pt_group)
        ArgumentHelper.enable_eplb(pt_group)
        pt_group.add_argument('--moe-backend',
                              choices=['default', 'deepgemm_mega_moe'],
                              default='default',
                              help='Routed MoE backend for GLM-5.3-Flash on a single SM90 node. '
                                   'DeepGEMM MegaMoE supports DP4 + EP4 + TP1, DP8 + EP8 + TP1, '
                                   'or DP4 + EP8 + TP2 with mutual CUDA '
                                   'peer access. DP4 was tested on four 141 GB H200 GPUs. Adjust the KV cache '
                                   'budget for the larger expert shards.')
        ArgumentHelper.role(pt_group)
        ArgumentHelper.migration_backend(pt_group)
        ArgumentHelper.cudagraph_capture_batch_sizes(pt_group)
        ArgumentHelper.piecewise_cudagraph_max_tokens(pt_group)
        ArgumentHelper.communication_backend(pt_group)
        # multi-node serving args
        node_rank_act = ArgumentHelper.node_rank(pt_group)
        num_nodes_act = ArgumentHelper.num_nodes(pt_group)

        # turbomind args
        tb_group = parser.add_argument_group('TurboMind engine arguments')
        # common engine args
        tb_group._group_actions.append(dtype_act)
        tb_group._group_actions.append(tp_act)
        tb_group._group_actions.append(session_len_act)
        tb_group._group_actions.append(max_batch_size_act)
        tb_group._group_actions.append(cache_max_entry_act)
        tb_group._group_actions.append(cache_block_seq_len_act)
        tb_group._group_actions.append(prefix_caching_act)
        tb_group._group_actions.append(max_prefill_token_num_act)
        tb_group._group_actions.append(quant_policy)
        tb_group._group_actions.append(model_format)
        tb_group._group_actions.append(num_nodes_act)
        tb_group._group_actions.append(node_rank_act)
        tb_group._group_actions.append(hf_overrides)
        tb_group._group_actions.append(disable_metrics)
        tb_group._group_actions.append(dp)
        tb_group._group_actions.append(ep_act)
        tb_group._group_actions.append(language_model_only)
        ArgumentHelper.cp(tb_group)
        ArgumentHelper.rope_scaling_factor(tb_group)
        ArgumentHelper.num_tokens_per_iter(tb_group)
        ArgumentHelper.max_prefill_iters(tb_group)
        ArgumentHelper.async_(tb_group)
        ArgumentHelper.communicator(tb_group)
        ArgumentHelper.moe_a2a_backend(tb_group)
        ArgumentHelper.dist_init_addr(tb_group)

        # vlm args
        vision_group = parser.add_argument_group('Vision model arguments')
        ArgumentHelper.vision_max_batch_size(vision_group)

        # spec decode
        ArgumentHelper.add_spec_group(parser)

        # kv transfer
        ArgumentHelper.kv_transfer_config(pt_group)

    @staticmethod
    def api_server(args):
        """Serve LLMs with restful api using fastapi."""
        from lmdeploy.archs import autoget_backend

        max_batch_size = args.max_batch_size if args.max_batch_size \
            else get_max_batch_size(args.device)
        is_s3_model = validate_runai_cli_model(args)
        if is_s3_model:
            configure_runai_streamer({} if args.model_loader_extra_config is None else args.model_loader_extra_config)
        backend = 'pytorch' if is_s3_model else args.backend
        if args.task is not None:
            # task protocols score through input logprobs, which only the PyTorch engine provides
            backend = 'pytorch'
        if backend != 'pytorch':
            # set auto backend mode
            backend = autoget_backend(args.model_path, trust_remote_code=args.trust_remote_code)

        kv_transfer_config = getattr(args, 'kv_transfer_config', None)
        if kv_transfer_config is not None and backend != 'pytorch':
            raise ValueError('--kv-transfer-config is supported only by the PyTorch engine; '
                             'set --backend pytorch to enable a KV connector')

        moe_backend = getattr(args, 'moe_backend', 'default')
        if moe_backend != 'default' and (backend != 'pytorch' or args.nnodes != 1):
            raise ValueError('--moe-backend requires the PyTorch engine on a single node.')

        if backend == 'pytorch':
            from lmdeploy.messages import PytorchEngineConfig
            adapters = get_lora_adapters(args.adapters)
            backend_config = PytorchEngineConfig(
                dtype=args.dtype,
                tp=args.tp,
                dcp=args.dcp,
                dp=args.dp,
                ep=args.ep,
                max_batch_size=max_batch_size,
                cache_max_entry_count=args.cache_max_entry_count,
                num_gpu_blocks=args.num_gpu_blocks,
                block_size=args.cache_block_seq_len,
                kernel_block_size=args.kernel_block_size,
                session_len=args.session_len,
                adapters=adapters,
                enable_prefix_caching=args.enable_prefix_caching,
                prefix_cache_state_budget=args.prefix_cache_state_budget,
                swa_recovery_policy=args.swa_recovery_policy,
                encoder_swa_bounded_replay=args.encoder_swa_bounded_replay,
                decoder_swa_bounded_replay=args.decoder_swa_bounded_replay,
                hot_swa_pool_backend=args.hot_swa_pool_backend,
                hot_swa_pool_slots=args.hot_swa_pool_slots,
                hot_swa_ttl_sec=args.hot_swa_ttl_sec,
                prefix_cache_decode_state_interval=args.prefix_cache_decode_state_interval,
                prefix_cache_decode_save_first=args.prefix_cache_decode_save_first,
                prefix_cache_decode_store_last_only=args.prefix_cache_decode_store_last_only,
                prefill_save_alignment=args.prefill_save_alignment,
                prefill_save_last_only=args.prefill_save_last_only,
                mooncake_state_save_slots=args.mooncake_state_save_slots,
                enable_replayssm=args.enable_replayssm,
                replayssm_buffer_len=args.replayssm_buffer_len,
                device_type=args.device,
                quant_policy=args.quant_policy,
                eager_mode=args.eager_mode,
                empty_init=args.empty_init,
                max_prefill_token_num=args.max_prefill_token_num,
                piecewise_cudagraph_max_tokens=args.piecewise_cudagraph_max_tokens,
                cudagraph_capture_batch_sizes=args.cudagraph_capture_batch_sizes,
                enable_microbatch=args.enable_microbatch,
                enable_eplb=args.enable_eplb,
                moe_backend=moe_backend,
                enable_metrics=not args.disable_metrics,
                role=EngineRole[args.role],
                migration_backend=MigrationBackend[args.migration_backend],
                model_format=args.model_format,
                hf_overrides=args.hf_overrides,
                language_model_only=args.language_model_only,
                logprobs_mode=args.logprobs_mode,
                dllm_block_length=args.dllm_block_length,
                dllm_unmasking_strategy=args.dllm_unmasking_strategy,
                dllm_denoising_steps=args.dllm_denoising_steps,
                dllm_confidence_threshold=args.dllm_confidence_threshold,
                enable_return_routed_experts=args.enable_return_routed_experts,
                enable_deterministic=args.enable_deterministic,
                distributed_executor_backend=args.distributed_executor_backend,
                download_dir=args.download_dir,
                model_loader_extra_config=args.model_loader_extra_config,
                kv_transfer_config=kv_transfer_config,
                communication_backend=args.communication_backend,
            )
        else:
            from lmdeploy.messages import TurbomindEngineConfig
            backend_config = TurbomindEngineConfig(dtype=args.dtype,
                                                   tp=args.tp,
                                                   dp=args.dp,
                                                   cp=args.cp,
                                                   ep=args.ep,
                                                   nnodes=args.nnodes,
                                                   node_rank=args.node_rank,
                                                   dist_init_addr=args.dist_init_addr,
                                                   max_batch_size=max_batch_size,
                                                   session_len=args.session_len,
                                                   model_format=args.model_format,
                                                   quant_policy=args.quant_policy,
                                                   rope_scaling_factor=args.rope_scaling_factor,
                                                   cache_max_entry_count=args.cache_max_entry_count,
                                                   cache_block_seq_len=args.cache_block_seq_len,
                                                   enable_prefix_caching=args.enable_prefix_caching,
                                                   max_prefill_token_num=args.max_prefill_token_num,
                                                   num_tokens_per_iter=args.num_tokens_per_iter,
                                                   max_prefill_iters=args.max_prefill_iters,
                                                   async_=args.async_,
                                                   communicator=args.communicator,
                                                   moe_a2a_backend=args.moe_a2a_backend,
                                                   language_model_only=args.language_model_only,
                                                   enable_metrics=not args.disable_metrics,
                                                   hf_overrides=args.hf_overrides)
        chat_template_config = get_chat_template(args.chat_template, args.model_path)
        speculative_config = get_speculative_config(args)

        from lmdeploy.messages import VisionConfig
        vision_config = VisionConfig(args.vision_max_batch_size)
        if args.dp == 1 or backend == 'turbomind':
            from lmdeploy.serve.openai.api_server import serve as run_api_server

            run_api_server(
                args.model_path,
                model_name=args.model_name,
                backend=backend,
                backend_config=backend_config,
                chat_template_config=chat_template_config,
                vision_config=vision_config,
                server_name=args.server_name,
                server_port=args.server_port if args.server_port is not None else 23333,
                monitoring_port=args.monitoring_port,
                management_api_mode=args.management_api_mode,
                management_key=args.management_key,
                management_api_host=args.management_api_host,
                management_api_port=args.management_api_port,
                allow_insecure_management=args.allow_insecure_management,
                allow_origins=args.allow_origins,
                allow_credentials=args.allow_credentials,
                allow_methods=args.allow_methods,
                allow_headers=args.allow_headers,
                allow_terminate_by_client=args.allow_terminate_by_client,
                enable_abort_handling=args.enable_abort_handling,
                log_level=args.log_level.upper(),
                api_keys=args.api_keys,
                ssl=args.ssl,
                proxy_url=args.proxy_url,
                max_log_len=args.max_log_len,
                disable_fastapi_docs=args.disable_fastapi_docs,
                max_concurrent_requests=args.max_concurrent_requests,
                trust_remote_code=args.trust_remote_code,
                reasoning_parser=args.reasoning_parser,
                tool_call_parser=args.tool_call_parser,
                speculative_config=speculative_config,
                allowed_media_domains=args.allowed_media_domains,
                generation_config=args.generation_config,
                task=args.task,
                decision_temperature=args.decision_temperature,
            )
        else:
            from lmdeploy.serve.openai.launch_server import launch_server

            launch_server(
                args.nnodes,
                args.node_rank,
                args.model_path,
                model_name=args.model_name,
                backend=backend,
                backend_config=backend_config,
                chat_template_config=chat_template_config,
                vision_config=vision_config,
                server_name=args.server_name,
                server_port=args.server_port,
                monitoring_port=args.monitoring_port,
                management_api_mode=args.management_api_mode,
                management_key=args.management_key,
                management_api_host=args.management_api_host,
                management_api_port=args.management_api_port,
                allow_insecure_management=args.allow_insecure_management,
                allow_origins=args.allow_origins,
                allow_credentials=args.allow_credentials,
                allow_methods=args.allow_methods,
                allow_headers=args.allow_headers,
                allow_terminate_by_client=args.allow_terminate_by_client,
                enable_abort_handling=args.enable_abort_handling,
                log_level=args.log_level.upper(),
                api_keys=args.api_keys,
                ssl=args.ssl,
                proxy_url=args.proxy_url,
                max_log_len=args.max_log_len,
                disable_fastapi_docs=args.disable_fastapi_docs,
                max_concurrent_requests=args.max_concurrent_requests,
                trust_remote_code=args.trust_remote_code,
                reasoning_parser=args.reasoning_parser,
                tool_call_parser=args.tool_call_parser,
                speculative_config=speculative_config,
                allowed_media_domains=args.allowed_media_domains,
                generation_config=args.generation_config,
                task=args.task,
                decision_temperature=args.decision_temperature,
            )

    @staticmethod
    def add_parsers():
        SubCliServe.add_parser_api_server()
