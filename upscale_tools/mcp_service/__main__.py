"""Run the stdio front end or standalone queue worker."""

import argparse
import logging
import os
from pathlib import Path

from .settings import ServiceSettings


def _gpu_index(value: str) -> int:
    try:
        index = int(value)
    except ValueError as error:
        raise argparse.ArgumentTypeError('GPU ID must be a non-negative integer.') from error
    if index < 0:
        raise argparse.ArgumentTypeError('GPU ID must be a non-negative integer.')
    return index


def main() -> None:
    parser = argparse.ArgumentParser(prog='upscaler-mcp')
    parser.add_argument('--root', required=True, type=Path, help='Private state directory containing config.json')
    commands = parser.add_subparsers(dest='command', required=True)
    commands.add_parser('serve', help='Serve the MCP tools over stdio')
    worker = commands.add_parser('worker', help='Process jobs independently of MCP sessions')
    worker.add_argument('--mode', choices=('cpu', 'gpu', 'auto'), default='auto')
    worker.add_argument('--gpu-id', type=_gpu_index, help='Physical CUDA GPU index')
    worker.add_argument('--vulkan-gpu-id', type=_gpu_index, help='Enable Waifu2x on this Vulkan GPU index')
    worker.add_argument('--once', action='store_true', help='Process at most one queued job')
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO)
    # Attachment URLs can carry short-lived credentials. Audit hostnames in our downloader.
    logging.getLogger('httpx2').setLevel(logging.WARNING)
    root: Path = args.root.resolve()
    settings = ServiceSettings.from_file(root / 'config.json')
    logging.info('MCP command=%s root=%s settings=%s', args.command, root, settings.model_dump_json())
    if args.command == 'serve':
        from .server import serve

        serve(root, settings)
        return

    if args.mode == 'cpu' and (args.gpu_id is not None or args.vulkan_gpu_id is not None):
        parser.error('A CPU worker cannot select a GPU.')
    logging.info('Worker mode=%s cuda_gpu_id=%s vulkan_gpu_id=%s once=%s',
                 args.mode, args.gpu_id, args.vulkan_gpu_id, args.once)
    if args.mode == 'cpu':
        os.environ['CUDA_VISIBLE_DEVICES'] = '-1'
    elif args.gpu_id is not None:
        os.environ['CUDA_VISIBLE_DEVICES'] = str(args.gpu_id)
    if args.mode == 'gpu':
        import torch

        if not torch.cuda.is_available():
            parser.error('The configured CUDA GPU is unavailable.')

    from .image_worker import ImageWorker
    from .jobs import JobStore

    ImageWorker(JobStore(root), settings, args.mode, 0 if args.gpu_id is not None else None, args.vulkan_gpu_id).run(once=args.once)


if __name__ == '__main__':
    main()
