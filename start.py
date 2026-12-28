"""从共享模型目录启动单卡 vLLM 和 FastAPI。"""
import argparse
import json
import os
from pathlib import Path
import signal
import socket
import subprocess
import sys
import tempfile
import time

import httpx
import yaml

from api_module.config import load_config
from vllm_module.serve import load_config as engine_config


def settings(root, gpu, engine_port, api_port):
    base = root / 'base/Qwen3-8B'
    adapters = {'ordered-best': str(root / 'adapters/causal')}
    forecast = root / 'adapters/forecast'
    if forecast.exists() and any(forecast.iterdir()):
        adapters['forecast'] = str(forecast)
    required = [base / 'config.json', base / 'tokenizer.json']
    index = base / 'model.safetensors.index.json'
    if index.exists():
        required.extend(base / name for name in set(json.loads(index.read_text())['weight_map'].values()))
    else:
        required.append(base / 'model.safetensors')
    for path in adapters.values():
        required.extend([Path(path) / 'adapter_config.json', Path(path) / 'adapter_model.safetensors'])
    for path in required:
        if not path.is_file() or not os.access(path, os.R_OK) or not path.stat().st_size:
            raise SystemExit(f'缺少可读的模型文件：{path}')
    engine = engine_config(Path('vllm_module/config.yaml'))
    engine.update(model=str(base), adapters=adapters, cuda_visible_devices=str(gpu),
                  host='127.0.0.1', port=engine_port, enable_lora=True)
    api = load_config()
    api.update(tokenizer_path=str(base), causal_model='ordered-best', chat_adapters=list(adapters),
               enable_prompt_tokens_details=engine['enable_prompt_tokens_details'],
               text_model=engine['served_model_name'], host='127.0.0.1', port=api_port,
               vllm_base_url=f'http://127.0.0.1:{engine_port}/v1')
    return engine, api


def wait_ready(children, url):
    deadline = time.monotonic() + 600
    with httpx.Client(trust_env=False, timeout=3) as client:
        while time.monotonic() < deadline:
            for child in children:
                if child.poll() is not None:
                    raise SystemExit(f'{child.args} 启动失败，退出码 {child.returncode}')
            try:
                response = client.get(url)
                if response.is_success:
                    return response.json()
            except httpx.TransportError:
                pass
            time.sleep(1)
    raise SystemExit(f'等待服务超时：{url}')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--models-dir', type=Path, default=Path('/DATACENTER4/qwen-models'))
    parser.add_argument('--gpu', type=int, required=True)
    parser.add_argument('--vllm-port', type=int, default=8012)
    parser.add_argument('--api-port', type=int, default=8022)
    parser.add_argument('--dry-run', action='store_true')
    parser.add_argument('--shared-gpu', action='store_true', help='40 GiB 共享卡低显存模式，需至少 24 GiB 空闲')
    args = parser.parse_args()
    root = args.models_dir.resolve()
    os.chdir(Path(__file__).resolve().parent)
    engine, api = settings(root, args.gpu, args.vllm_port, args.api_port)
    if args.shared_gpu:
        engine.update(gpu_memory_utilization=0.50, enforce_eager=True, max_model_len=16384,
                      max_num_seqs=8, max_num_batched_tokens=1024)
        api['max_context_tokens'] = 16384
    if args.dry_run:
        print(yaml.safe_dump({'vllm': engine, 'api': api}))
        return
    with socket.socket() as first, socket.socket() as second:
        for sock, port in [(first, args.vllm_port), (second, args.api_port)]:
            sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            sock.bind(('127.0.0.1', port))
            sock.listen()
    busy = subprocess.check_output(['nvidia-smi', '-i', str(args.gpu), '--query-compute-apps=pid',
                                    '--format=csv,noheader'], text=True).strip()
    if args.shared_gpu:
        info = subprocess.check_output(['nvidia-smi', '-i', str(args.gpu), '--query-gpu=memory.free,memory.total',
                                        '--format=csv,noheader,nounits'], text=True)
        free, total = map(int, info.split(','))
        if free < max(24576, total / 2 + 4096):
            raise SystemExit(f'共享模式显存余量不足，当前空闲 {free} MiB')
    elif busy:
        raise SystemExit(f'GPU {args.gpu} 已有计算进程：{busy}')
    children = []
    signal.signal(signal.SIGTERM, lambda *_: sys.exit(0))
    with tempfile.TemporaryDirectory() as tmp:
        env = dict(os.environ, CUDA_DEVICE_ORDER='PCI_BUS_ID', NO_PROXY='*', no_proxy='*')
        try:
            for module, cfg in [('vllm_module', engine), ('api_module', api)]:
                config = Path(tmp) / f'{module}.yaml'
                config.write_text(yaml.safe_dump(cfg))
                cmd = [sys.executable, '-m', module]
                if module == 'vllm_module':
                    cmd.extend(['--config', str(config)])
                    url = api['vllm_base_url'] + '/models'
                else:
                    env.update(CAUSAL_API_CONFIG=str(config), CUDA_VISIBLE_DEVICES='')
                    url = f'http://127.0.0.1:{args.api_port}/health'
                children.append(subprocess.Popen(cmd, env=env, start_new_session=True))
                print(url, wait_ready(children, url), flush=True)
            while all(p.poll() is None for p in children):
                time.sleep(1)
            raise SystemExit('服务意外退出，请检查日志')
        finally:
            for p in reversed(children):
                if p.poll() is None:
                    p.terminate()
                    try:
                        p.wait(timeout=30)
                    except subprocess.TimeoutExpired:
                        os.killpg(p.pid, signal.SIGKILL)
                        p.wait()


if __name__ == '__main__':
    main()
