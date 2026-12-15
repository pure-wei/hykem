#!/usr/bin/env python3
"""Loopback TLS: client-observed timings, two cores per process."""
import argparse
import csv
from pathlib import Path
import subprocess
import selectors


def exchange(binary, cores, directory, mode, connections, window, external=None):
    base = ['taskset', '-c']
    server_cmd = base + [cores[0], external or binary, "native" if external else mode, str(connections), str(window),
                         directory/'cuda_v2.yaml', directory/'reverse_split.yaml']
    with subprocess.Popen(server_cmd, stdout=subprocess.PIPE, text=True) as server:
        try:
            with selectors.DefaultSelector() as watch:
                watch.register(server.stdout, selectors.EVENT_READ)
                if not watch.select(timeout=20):
                    raise TimeoutError('listener startup')
                ports = server.stdout.readline().split()
            if len(ports) != 2:
                raise RuntimeError('server did not publish two ports')
            client_cmd = base + [cores[1], binary, 'client', str(connections), str(window), *ports]
            client = subprocess.check_output(client_cmd, text=True, timeout=40).strip().split(',')
            stats = server.communicate(timeout=20)[0].strip().split(',')
            if server.returncode or len(stats) != 7 or len(client) != 7:
                raise RuntimeError(f'failed TCP/TLS pair: {mode} {window}')
            return [*client[:5], *stats[4:]]
        finally:
            if server.poll() is None:
                server.terminate()
                server.wait(timeout=10)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--binary', type=Path, default=Path('build-v10/bench_tls_tcp'))
    parser.add_argument('--directory', type=Path, default=Path('results/v10_sm89'))
    parser.add_argument('--concurrency', type=int, nargs='+', default=[128, 512])
    parser.add_argument('--rounds', type=int, default=7)
    parser.add_argument('--connections', type=int, default=1024)
    parser.add_argument('--cpus', default='0,2,4,6')
    parser.add_argument('--output', default='tcp.csv')
    parser.add_argument('--external', action='store_true', help='add BoringSSL and AWS-LC servers')
    args = parser.parse_args()
    if args.external and args.output == 'tcp.csv':
        args.output = 'tcp_external.csv'
    cores = args.cpus.split(',')
    if len(cores)!=4 or len(set(cores))!=4:
        parser.error('need four distinct physical cores')
    split = [','.join(cores[:2]), ','.join(cores[2:])]
    modes = ['native', 'forward', 'reverse', 'fixed64']
    extra = {'boringssl': Path('third_party/boring-build/bench_tls_tcp'),
             'aws_lc': Path('third_party/aws-build/bench_tls_tcp')} if args.external else {}
    modes.extend(extra)
    with (args.directory/args.output).open('w', newline='') as out:
        writer = csv.writer(out,lineterminator='\n')
        writer.writerow(['concurrency','mode','round','order','connections','server_cpus','client_cpus',
                         'handshakes_per_s','p50_us','p95_us','p99_us','client_cpu_us','server_cpu_us',
                         'gpu_requests','gpu_batches'])
        for window in args.concurrency:
            for r in range(args.rounds+1):
                for index in range(len(modes)):
                    mode = modes[(index+r) % len(modes)]
                    row = exchange(args.binary, split, args.directory, mode, args.connections if r else window, window, extra.get(mode))
                    if r:
                        writer.writerow([window,mode,r,index+1,args.connections,*split,*row])
                out.flush()


if __name__ == '__main__':
    main()
