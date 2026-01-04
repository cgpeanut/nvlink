import torch
import torch.distributed as dist
import time
import os
import subprocess
from typing import Tuple, List, Optional
## 
# This PyTorch module provides a comprehensive NVLink benchmarking suite that:
# get_nvlink_status() - Queries nvidia-smi to detect NVLink availability and status
# check_nvlink_p2p_access() - Verifies peer-to-peer access between GPUs
# benchmark_nvlink_allreduce() - Measures NCCL collective communication bandwidth via NVLink
# benchmark_nvlink_p2p_transfer() - Measures unidirectional GPU-to-GPU transfer rates
# benchmark_nvlink_bidirectional() - Measures simultaneous bidirectional transfer 
# (matching GA102's 112.5 GB/sec theoretical bandwidth)
# run_nvlink_benchmark_suite() - Comprehensive test across multiple transfer sizes
# Helper functions - Statistics calculation and formatted report generation
# The benchmarks align with the GA102 NVLink specifications from the whitepaper 
# (4 links providing 56.25 GB/sec per direction, 112.5 GB/sec bidirectional).

def get_nvlink_status() -> dict:
    """
    Query NVLink status using nvidia-smi.
    
    Returns:
        dict: NVLink information including link count and per-link status
    """
    try:
        # Query NVLink status
        result = subprocess.run(
            ['nvidia-smi', 'nvlink', '--status', '-s'],
            capture_output=True,
            text=True,
            timeout=10
        )
        
        nvlink_info = {
            'available': False,
            'links': [],
            'total_bandwidth_gbps': 0.0
        }
        
        if result.returncode == 0:
            lines = result.stdout.strip().split('\n')
            nvlink_info['available'] = True
            
            # Parse NVLink information
            for i, line in enumerate(lines):
                if 'NVLink' in line:
                    link_status = 'active' if 'Active' in line else 'inactive'
                    nvlink_info['links'].append({
                        'link_id': i,
                        'status': link_status
                    })
            
            # Calculate theoretical bandwidth (based on GA102 spec: 4 links × 14.0625 GB/sec/direction)
            if len(nvlink_info['links']) > 0:
                # Per direction: 4 links × 14.0625 GB/sec = 56.25 GB/sec
                # Total bidirectional: 112.5 GB/sec
                nvlink_info['per_direction_gbps'] = len(nvlink_info['links']) * 14.0625 * 8  # Convert to Gbps
                nvlink_info['bidirectional_gbps'] = len(nvlink_info['links']) * 28.125 * 8  # Convert to Gbps
        
        return nvlink_info
        
    except Exception as e:
        return {'available': False, 'error': str(e), 'links': []}


def check_nvlink_p2p_access(index: int = 0) -> dict:
    """
    Check if peer-to-peer access is available between GPUs.
    
    Args:
        index: GPU index to check
        
    Returns:
        dict: P2P access information
    """
    if not torch.cuda.is_available():
        return {'available': False, 'reason': 'CUDA not available'}
    
    num_gpus = torch.cuda.device_count()
    
    if num_gpus < 2:
        return {'available': False, 'reason': 'Less than 2 GPUs available'}
    
    p2p_info = {
        'can_access_peer': {},
        'p2p_bandwidth_matrix': {}
    }
    
    for i in range(num_gpus):
        for j in range(num_gpus):
            if i != j:
                can_access = torch.cuda.can_device_access_peer(i, j)
                p2p_info['can_access_peer'][f"{i}->{j}"] = can_access
    
    return p2p_info


def benchmark_nvlink_allreduce(
    size_mb: int = 256,
    num_iterations: int = 100,
    warmup_iterations: int = 10,
    device: Optional[torch.device] = None
) -> dict:
    """
    Benchmark NVLink bandwidth using NCCL all-reduce operation.
    
    This measures the effective bandwidth when synchronizing data across
    NVLink-connected GPUs using collective communication.
    
    Args:
        size_mb: Size of tensor to transfer in megabytes
        num_iterations: Number of benchmark iterations
        warmup_iterations: Number of warmup iterations before timing
        device: Device to use (uses current CUDA device if None)
        
    Returns:
        dict: Benchmark results including bandwidth statistics
    """
    if device is None:
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    if not torch.cuda.is_available():
        return {'error': 'CUDA not available'}
    
    # Initialize distributed backend if not already initialized
    if not dist.is_initialized():
        # For single-process multi-GPU benchmarking
        local_rank = 0
        torch.cuda.set_device(local_rank)
        
        # Use NCCL backend for GPU communication
        dist.init_process_group(
            backend='nccl',
            init_method='env://',
            world_size=1,
            rank=0
        )
    
    size_bytes = size_mb * 1024 * 1024
    num_elements = size_bytes // 4  # float32 = 4 bytes
    
    # Create tensor on GPU
    tensor = torch.randn(num_elements, dtype=torch.float32, device=device)
    
    results = {
        'size_mb': size_mb,
        'iterations': num_iterations,
        'bandwidths_gb_per_sec': [],
        'unit': 'GB/sec'
    }
    
    # Warmup phase
    for _ in range(warmup_iterations):
        dist.all_reduce(tensor, op=dist.ReduceOp.SUM)
    
    torch.cuda.synchronize()
    
    # Benchmark phase
    for i in range(num_iterations):
        start_time = time.perf_counter()
        
        dist.all_reduce(tensor, op=dist.ReduceOp.SUM)
        
        torch.cuda.synchronize()
        end_time = time.perf_counter()
        
        elapsed_ms = (end_time - start_time) * 1000
        elapsed_sec = end_time - start_time
        
        # All-reduce transfers data to all GPUs, so for N GPUs:
        # Total data transferred = size_bytes * (N-1) for ring algorithm
        # For 2 GPUs: 1× size_bytes each direction, but measured as single operation
        # Bandwidth = data_size / time
        bandwidth_gb_per_sec = (size_mb / 1000) / elapsed_sec  # Convert MB to GB
        
        results['bandwidths_gb_per_sec'].append(bandwidth_gb_per_sec)
    
    # Calculate statistics
    if results['bandwidths_gb_per_sec']:
        bandwidths = results['bandwidths_gb_per_sec']
        results['mean_bandwidth_gb_per_sec'] = sum(bandwidths) / len(bandwidths)
        results['min_bandwidth_gb_per_sec'] = min(bandwidths)
        results['max_bandwidth_gb_per_sec'] = max(bandwidths)
        results['std_dev'] = calculate_std_dev(bandwidths)
        results['median_bandwidth_gb_per_sec'] = calculate_median(bandwidths)
    
    # Clean up
    if dist.is_initialized():
        dist.destroy_process_group()
    
    return results


def benchmark_nvlink_p2p_transfer(
    size_mb: int = 256,
    num_iterations: int = 100,
    warmup_iterations: int = 10,
    src_device: int = 0,
    dst_device: int = 1
) -> dict:
    """
    Benchmark NVLink peer-to-peer (P2P) transfer bandwidth.
    
    This directly measures the GPU-to-GPU memory transfer rate
    via NVLink using P2P copy operations.
    
    Args:
        size_mb: Size of tensor to transfer in megabytes
        num_iterations: Number of benchmark iterations
        warmup_iterations: Number of warmup iterations before timing
        src_device: Source GPU device index
        dst_device: Destination GPU device index
        
    Returns:
        dict: Benchmark results including bandwidth statistics
    """
    if not torch.cuda.is_available():
        return {'error': 'CUDA not available'}
    
    num_gpus = torch.cuda.device_count()
    
    if src_device >= num_gpus or dst_device >= num_gpus:
        return {'error': f'Invalid GPU device. Only {num_gpus} GPUs available'}
    
    if src_device == dst_device:
        return {'error': 'Source and destination devices must be different'}
    
    # Check P2P access
    p2p_info = check_nvlink_p2p_access()
    p2p_key = f"{src_device}->{dst_device}"
    
    if p2p_info.get('can_access_peer', {}).get(p2p_key, False) == False:
        return {
            'error': f'P2P access not available between GPU{src_device} and GPU{dst_device}',
            'p2p_info': p2p_info
        }
    
    size_bytes = size_mb * 1024 * 1024
    num_elements = size_bytes // 4  # float32 = 4 bytes
    
    # Create tensors on source and destination GPUs
    src_tensor = torch.randn(num_elements, dtype=torch.float32, device=f'cuda:{src_device}')
    dst_tensor = torch.zeros(num_elements, dtype=torch.float32, device=f'cuda:{dst_device}')
    
    results = {
        'size_mb': size_mb,
        'src_device': src_device,
        'dst_device': dst_device,
        'iterations': num_iterations,
        'bandwidths_gb_per_sec': [],
        'unit': 'GB/sec'
    }
    
    # Warmup phase
    for _ in range(warmup_iterations):
        dst_tensor.copy_(src_tensor, non_blocking=True)
    
    torch.cuda.synchronize()
    
    # Benchmark phase - bidirectional transfer
    for i in range(num_iterations):
        # Measure unidirectional transfer (src -> dst)
        start_time = time.perf_counter()
        dst_tensor.copy_(src_tensor, non_blocking=True)
        torch.cuda.synchronize()
        end_time = time.perf_counter()
        
        elapsed_sec = end_time - start_time
        bandwidth_gb_per_sec = size_mb / 1000 / elapsed_sec  # Convert MB to GB
        
        results['bandwidths_gb_per_sec'].append(bandwidth_gb_per_sec)
    
    # Calculate statistics
    if results['bandwidths_gb_per_sec']:
        bandwidths = results['bandwidths_gb_per_sec']
        results['mean_bandwidth_gb_per_sec'] = sum(bandwidths) / len(bandwidths)
        results['min_bandwidth_gb_per_sec'] = min(bandwidths)
        results['max_bandwidth_gb_per_sec'] = max(bandwidths)
        results['std_dev'] = calculate_std_dev(bandwidths)
        results['median_bandwidth_gb_per_sec'] = calculate_median(bandwidths)
    
    return results


def benchmark_nvlink_bidirectional(
    size_mb: int = 256,
    num_iterations: int = 100,
    warmup_iterations: int = 10,
    gpu0: int = 0,
    gpu1: int = 1
) -> dict:
    """
    Benchmark bidirectional NVLink transfer bandwidth.
    
    Measures simultaneous data transfer in both directions between
    two GPUs connected via NVLink.
    
    Args:
        size_mb: Size of tensor to transfer in megabytes per direction
        num_iterations: Number of benchmark iterations
        warmup_iterations: Number of warmup iterations before timing
        gpu0: First GPU device index
        gpu1: Second GPU device index
        
    Returns:
        dict: Benchmark results including combined bandwidth statistics
    """
    if not torch.cuda.is_available():
        return {'error': 'CUDA not available'}
    
    num_gpus = torch.cuda.device_count()
    
    if gpu0 >= num_gpus or gpu1 >= num_gpus:
        return {'error': f'Invalid GPU device. Only {num_gpus} GPUs available'}
    
    if gpu0 == gpu1:
        return {'error': 'gpu0 and gpu1 must be different'}
    
    size_bytes = size_mb * 1024 * 1024
    num_elements = size_bytes // 4
    
    # Create tensors
    tensor_gpu0 = torch.randn(num_elements, dtype=torch.float32, device=f'cuda:{gpu0}')
    tensor_gpu1 = torch.randn(num_elements, dtype=torch.float32, device=f'cuda:{gpu1}')
    
    results = {
        'size_mb_per_direction': size_mb,
        'gpu0': gpu0,
        'gpu1': gpu1,
        'iterations': num_iterations,
        'combined_bandwidths_gb_per_sec': [],
        'unit': 'GB/sec (combined bidirectional)'
    }
    
    # Warmup
    for _ in range(warmup_iterations):
        # Simultaneous transfers
        event_start = torch.cuda.Event(enable_timing=True)
        event_end = torch.cuda.Event(enable_timing=True)
        
        event_start.record()
        stream0 = torch.cuda.Stream(device=gpu0)
        stream1 = torch.cuda.Stream(device=gpu1)
        
        with torch.cuda.stream(stream0):
            dst_tensor = torch.empty(num_elements, dtype=torch.float32, device=f'cuda:{gpu1}')
            dst_tensor.copy_(tensor_gpu0, non_blocking=True)
        
        with torch.cuda.stream(stream1):
            dst_tensor = torch.empty(num_elements, dtype=torch.float32, device=f'cuda:{gpu0}')
            dst_tensor.copy_(tensor_gpu1, non_blocking=True)
        
        event_end.record()
        torch.cuda.synchronize()
    
    # Benchmark
    for i in range(num_iterations):
        event_start = torch.cuda.Event(enable_timing=True)
        event_end = torch.cuda.Event(enable_timing=True)
        
        event_start.record()
        
        stream0 = torch.cuda.Stream(device=gpu0)
        stream1 = torch.cuda.Stream(device=gpu1)
        
        with torch.cuda.stream(stream0):
            dst_tensor_0 = torch.empty(num_elements, dtype=torch.float32, device=f'cuda:{gpu1}')
            dst_tensor_0.copy_(tensor_gpu0, non_blocking=True)
        
        with torch.cuda.stream(stream1):
            dst_tensor_1 = torch.empty(num_elements, dtype=torch.float32, device=f'cuda:{gpu0}')
            dst_tensor_1.copy_(tensor_gpu1, non_blocking=True)
        
        event_end.record()
        torch.cuda.synchronize()
        
        elapsed_sec = event_start.elapsed_time(event_end) / 1000  # Convert ms to seconds
        
        # Combined bandwidth: data transferred in both directions
        # Total data = size_bytes (gpu0->gpu1) + size_bytes (gpu1->gpu0)
        total_data_gb = (size_mb * 2) / 1000  # Convert to GB
        combined_bandwidth = total_data_gb / elapsed_sec
        
        results['combined_bandwidths_gb_per_sec'].append(combined_bandwidth)
    
    # Calculate statistics
    if results['combined_bandwidths_gb_per_sec']:
        bandwidths = results['combined_bandwidths_gb_per_sec']
        results['mean_bandwidth_gb_per_sec'] = sum(bandwidths) / len(bandwidths)
        results['min_bandwidth_gb_per_sec'] = min(bandwidths)
        results['max_bandwidth_gb_per_sec'] = max(bandwidths)
        results['std_dev'] = calculate_std_dev(bandwidths)
        results['median_bandwidth_gb_per_sec'] = calculate_median(bandwidths)
    
    return results


def run_nvlink_benchmark_suite(
    sizes_mb: List[int] = [64, 128, 256, 512, 1024],
    num_iterations: int = 50,
    warmup_iterations: int = 5
) -> dict:
    """
    Run comprehensive NVLink benchmark suite.
    
    Tests various transfer sizes to characterize NVLink bandwidth
    across different data sizes.
    
    Args:
        sizes_mb: List of transfer sizes in megabytes to test
        num_iterations: Number of iterations per test
        warmup_iterations: Number of warmup iterations
        
    Returns:
        dict: Complete benchmark results
    """
    if not torch.cuda.is_available():
        return {'error': 'CUDA not available'}
    
    num_gpus = torch.cuda.device_count()
    
    results = {
        'gpu_count': num_gpus,
        'nvlink_status': get_nvlink_status(),
        'p2p_access': check_nvlink_p2p_access(),
        'p2p_benchmarks': {},
        'bidirectional_benchmarks': {},
        'theoretical_bandwidth': {
            'per_direction_gb_per_sec': 56.25,  # GA102 spec: 4 links × 14.0625 GB/sec
            'bidirectional_gb_per_sec': 112.5   # GA102 spec: total bandwidth
        }
    }
    
    if num_gpus < 2:
        return {'error': 'At least 2 GPUs required for NVLink benchmarking'}
    
    # Get NVLink status
    nvlink_info = get_nvlink_status()
    if not nvlink_info.get('available', False):
        return {'error': 'NVLink not available on this system'}
    
    print(f"NVLink Status: {nvlink_info}")
    print(f"Running benchmark suite across {len(sizes_mb)} transfer sizes...")
    
    # P2P benchmarks for each size
    for size_mb in sizes_mb:
        print(f"  Testing P2P transfer: {size_mb} MB...")
        p2p_result = benchmark_nvlink_p2p_transfer(
            size_mb=size_mb,
            num_iterations=num_iterations,
            warmup_iterations=warmup_iterations
        )
        results['p2p_benchmarks'][f'{size_mb}mb'] = p2p_result
    
    # Bidirectional benchmarks
    if num_gpus >= 2:
        print(f"  Testing bidirectional transfer...")
        bidirectional_result = benchmark_nvlink_bidirectional(
            size_mb=sizes_mb[-1],  # Use largest size
            num_iterations=num_iterations,
            warmup_iterations=warmup_iterations
        )
        results['bidirectional_benchmarks'] = bidirectional_result
    
    # Summary
    results['summary'] = summarize_benchmarks(results)
    
    return results


def summarize_benchmarks(benchmark_results: dict) -> dict:
    """
    Generate summary statistics from benchmark results.
    
    Args:
        benchmark_results: Complete benchmark results dictionary
        
    Returns:
        dict: Summary with key metrics
    """
    summary = {
        'p2p_mean_bandwidth_gb_per_sec': 0,
        'p2p_efficiency_vs_theoretical': 0,
        'bidirectional_mean_bandwidth_gb_per_sec': 0,
        'bidirectional_efficiency_vs_theoretical': 0
    }
    
    # Calculate P2P efficiency
    p2p_results = benchmark_results.get('p2p_benchmarks', {})
    if p2p_results:
        p2p_bandwidths = []
        for size_result in p2p_results.values():
            if 'mean_bandwidth_gb_per_sec' in size_result:
                p2p_bandwidths.append(size_result['mean_bandwidth_gb_per_sec'])
        
        if p2p_bandwidths:
            # Average across all sizes
            summary['p2p_mean_bandwidth_gb_per_sec'] = sum(p2p_bandwidths) / len(p2p_bandwidths)
            
            # Efficiency vs theoretical (56.25 GB/sec per direction for GA102)
            theoretical = benchmark_results.get('theoretical_bandwidth', {}).get('per_direction_gb_per_sec', 56.25)
            if theoretical > 0:
                summary['p2p_efficiency_vs_theoretical'] = (
                    summary['p2p_mean_bandwidth_gb_per_sec'] / theoretical * 100
                )
    
    # Calculate bidirectional efficiency
    bidir_results = benchmark_results.get('bidirectional_benchmarks', {})
    if 'mean_bandwidth_gb_per_sec' in bidir_results:
        summary['bidirectional_mean_bandwidth_gb_per_sec'] = bidir_results['mean_bandwidth_gb_per_sec']
        
        theoretical = benchmark_results.get('theoretical_bandwidth', {}).get('bidirectional_gb_per_sec', 112.5)
        if theoretical > 0:
            summary['bidirectional_efficiency_vs_theoretical'] = (
                summary['bidirectional_mean_bandwidth_gb_per_sec'] / theoretical * 100
            )
    
    return summary


def calculate_std_dev(values: List[float]) -> float:
    """Calculate standard deviation of a list of values."""
    if len(values) < 2:
        return 0.0
    mean = sum(values) / len(values)
    variance = sum((x - mean) ** 2 for x in values) / (len(values) - 1)
    return variance ** 0.5


def calculate_median(values: List[float]) -> float:
    """Calculate median of a list of values."""
    sorted_values = sorted(values)
    n = len(sorted_values)
    if n % 2 == 0:
        return (sorted_values[n//2 - 1] + sorted_values[n//2]) / 2
    else:
        return sorted_values[n//2]


def print_benchmark_report(results: dict) -> None:
    """
    Print formatted benchmark report.
    
    Args:
        results: Benchmark results dictionary
    """
    print("\n" + "="*60)
    print("NVLink Benchmark Report")
    print("="*60)
    
    if 'error' in results:
        print(f"Error: {results['error']}")
        return
    
    print(f"\nNVLink Status: {results.get('nvlink_status', {}).get('available', 'Unknown')}")
    
    print(f"\nTheoretical Bandwidth (GA102):")
    print(f"  Per-direction: {results['theoretical_bandwidth']['per_direction_gb_per_sec']:.2f} GB/sec")
    print(f"  Bidirectional: {results['theoretical_bandwidth']['bidirectional_gb_per_sec']:.2f} GB/sec")
    
    print(f"\nP2P Transfer Benchmarks:")
    for size, benchmark in results.get('p2p_benchmarks', {}).items():
        if 'mean_bandwidth_gb_per_sec' in benchmark:
            print(f"  {size}: {benchmark['mean_bandwidth_gb_per_sec']:.2f} GB/sec "
                  f"(±{benchmark.get('std_dev', 0):.2f})")
    
    print(f"\nBidirectional Transfer Benchmarks:")
    bidir = results.get('bidirectional_benchmarks', {})
    if 'mean_bandwidth_gb_per_sec' in bidir:
        print(f"  Combined: {bidir['mean_bandwidth_gb_per_sec']:.2f} GB/sec "
              f"(±{bidir.get('std_dev', 0):.2f})")
    
    summary = results.get('summary', {})
    print(f"\nSummary:")
    print(f"  P2P Average Bandwidth: {summary.get('p2p_mean_bandwidth_gb_per_sec', 0):.2f} GB/sec")
    print(f"  P2P Efficiency: {summary.get('p2p_efficiency_vs_theoretical', 0):.1f}%")
    print(f"  Bidirectional Average: {summary.get('bidirectional_mean_bandwidth_gb_per_sec', 0):.2f} GB/sec")
    print(f"  Bidirectional Efficiency: {summary.get('bidirectional_efficiency_vs_theoretical', 0):.1f}%")
    
    print("="*60 + "\n")


# Example usage
if __name__ == "__main__":
    # Check if NVLink is available
    print("Checking NVLink status...")
    nvlink_status = get_nvlink_status()
    print(f"NVLink available: {nvlink_status['available']}")
    if nvlink_status['available']:
        print(f"Number of NVLink links: {len(nvlink_status.get('links', []))}")
    
    # Check P2P access
    print("\nChecking P2P access between GPUs...")
    p2p_info = check_nvlink_p2p_access()
    print(f"P2P access info: {p2p_info}")
    
    # Run comprehensive benchmark if 2+ GPUs with NVLink
    if torch.cuda.is_available() and torch.cuda.device_count() >= 2:
        print("\nRunning NVLink benchmark suite...")
        results = run_nvlink_benchmark_suite(
            sizes_mb=[64, 128, 256, 512],
            num_iterations=20,
            warmup_iterations=5
        )
        print_benchmark_report(results)
    else:
        print("Need 2+ GPUs for NVLink benchmarking")
