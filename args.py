from loguru import logger
import os
import sys
from typing import Optional

from vllm.config import KVTransferConfig
from vllm.distributed.kv_events import KVEventsConfig
from vllm.engine.arg_utils import AsyncEngineArgs
from vllm.utils import FlexibleArgumentParser


class Config:
    """Command line parameters or defaults"""

    # fastapi args
    fastapi_host: str
    fastapi_port: int 
    
    # storage path
    storage_path: str

    # rest vLLM args
    engine_args: AsyncEngineArgs


def parse_args() -> Config:
    parser = FlexibleArgumentParser(
        description="multi modal api server"
    )
    parser.add_argument(
        "--address",
        type=str,
        default="http://0.0.0.0:18081",
        help=f"listen ip and port for fast api. Default: http://0.0.0.0:18081",
    )
    parser.add_argument(
        "--vllm-config",
        type=str,
        default="./vllm-args-config.yaml",
        help="Path to vLLM config file (YAML).",
    )
    parser.add_argument(
        "--storage-path",
        type=str,
        default="/mnt/hcufs",
        help="Base storage path for input/output files. Default: /mnt/hcufs",
    )

    parser = AsyncEngineArgs.add_cli_args(parser)
    args = parser.parse_args()

    address_parts = args.address.split(":")
    if len(address_parts) != 2 or not address_parts[1].isdigit():
        logger.error(f"invalid args --address {args.address}")
        raise ValueError("invalid args")
    
    config = Config()
    config.fastapi_host = address_parts[0]
    config.fastapi_port = int(address_parts[1])
    config.storage_path = args.storage_path
    
    engine_args = AsyncEngineArgs.from_cli_args(args)
    config.engine_args = engine_args
    
    logger.info(f"Model path from args: {engine_args.model}")
    if hasattr(engine_args, 'served_model_name') and engine_args.served_model_name:
        logger.info(f"Served model name: {engine_args.served_model_name}")

    return config

def overwrite_args(config):
    """Set vLLM defaults for Dynamo."""
    assert (
        config.side_channel_port is not None
    ), "Must set the kv_port, use configure_ports_with_etcd"

    dp_rank = config.engine_args.data_parallel_rank or 0

    # Set kv_transfer_config based on LMCache setting
    if ENABLE_LMCACHE:
        if config.is_prefill_worker:
            # Prefill worker use LMCache with disaggregated serving (MultiConnector) for disaggregated serving
            kv_transfer_config = KVTransferConfig(
                kv_connector="MultiConnector",
                kv_role="kv_both",
                kv_connector_extra_config={
                    "connectors": [
                        {"kv_connector": "LMCacheConnectorV1", "kv_role": "kv_both"},
                        {
                            "kv_connector": "NixlConnector",
                            "kv_role": "kv_both",
                        },
                    ]
                },
            )
            logger.info("Using LMCache with MultiConnector serving")
        else:
            # If enable lmcache, single node in default uses single connector serving
            kv_transfer_config = KVTransferConfig(
                kv_connector="LMCacheConnectorV1", kv_role="kv_both"
            )
            logger.info("Using LMCache with LMCacheConnector serving")

    else:
        kv_transfer_config = KVTransferConfig(
            kv_connector="NixlConnector", kv_role="kv_both"
        )
        logger.info("Using NixlConnector configuration")

    defaults = {
        "task": "generate",
        # As of vLLM >=0.10.0 the engine unconditionally calls
        # `sampling_params.update_from_tokenizer(...)`, so we can no longer
        # skip tokenizer initialisation.  Setting this to **False** avoids
        # a NoneType error when the processor accesses the tokenizer.
        "skip_tokenizer_init": False,
        "disable_log_requests": True,
        # KV routing relies on logging KV metrics
        "disable_log_stats": False,
        "kv_transfer_config": kv_transfer_config,
    }

    if config.engine_args.enable_prefix_caching:
        # If caching, send events
        defaults |= {
            # Always setting up kv events if enable prefix cache.
            "kv_events_config": KVEventsConfig(
                enable_kv_cache_events=True,
                publisher="zmq",
                endpoint=f"tcp://*:{config.kv_port - dp_rank}",  # vLLM will iterate dp_rank for us, so we need to subtract it out TODO: fix in vLLM
            )
        }

    set_side_channel_host_and_port(config)

    logger.debug("Setting Dynamo defaults for vLLM")
    for key, value in defaults.items():
        if hasattr(config.engine_args, key):
            setattr(config.engine_args, key, value)
            logger.debug(f" engine_args.{key} = {value}")
        else:
            raise ValueError(f"{key} not found in AsyncEngineArgs from vLLM.")
