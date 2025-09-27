pytorch, tinygrad, tvm, mojo, jax, flax, xla, nccl, zluda, nouveau, burn, triton, sklearn, deepseek - DeepEp, cuBLAS
all kernel work check
model work with kernel
pytorch tinygrad ops


first i try to flash attention in max kernel
see triton kernel umar jamil

pytorch tinygrad kernel
burn and mojo kernel

flash attention paper


all2all for pytorch and submission
class PyTorchAllToAll:
def __init__():
def dispatch(self, dp_x: torch.Tensor, indices: torch.Tensor):
def combine(
def custom_kernel(data: input_t) -> output_t:


DeepEp 
Buffer.get_dispatch_config(group.size()),
Buffer.get_combine_config(group.size()),
config.get_nvl_buffer_size_hint(hidden_bytes, group.size()), num_nvl_bytes
config.get_rdma_buffer_size_hint(hidden_bytes, group.size()), num_rdma_bytes

from deep_ep import Buffer
Buffer check in nvswhmem
from deep_ep.utils import EventHandle, EventOverlap
EventHandle, EventOverlap for backward
in DeepEp runtime and config

loop remove DeepEp or jax 

tccl gpumode

nccl iris rccl thunderkitten mpi tvm llm.c olmoe
ops and layer
cudnn, cublas for matmul, transformer, xformers attn and lamda attn, cuda attn kernel, and then some llm.c, vllm, megatronlm

tinygrad pytorch , jax 
mamba jax 
deepseed mesa dualpipe


compiler for mlir llvm and clr for nccl
bytedance flux
how mamba use all2all 
tenstront gpu all2all


id 43957


this is need for test eval 167
def _run_distributed_test(test: TestCase, rank: int):
    """
    Runs a single test case. Do not call directly
    """
    from submission import custom_kernel
    import torch.distributed as dist
    world_size = test.args["world_size"]
    os.environ["MASTER_ADDR"] = "127.0.0.1"
    os.environ["MASTER_PORT"] = "12356"
    dist.init_process_group("nccl", init_method="env://", rank=rank, world_size=world_size, device_id=torch.device(f'cuda:{rank}'))
    try:
        data = generate_input(**test.args, rank=rank)
        torch.cuda.synchronize()
        submission_output = custom_kernel(_clone_data(data, rank))
        torch.cuda.synchronize()
        return wrap_check_implementation(data, submission_output)
    finally:
        dist.destroy_process_group()




Fast MI300X AllToAll Implementation Analysis
This implementation achieves high performance through several key algorithmic and engineering optimizations. Here's why it runs fast:
Core Performance Optimizations
1. Vectorized Token ID Generation
pythonar = self._get_arange_total(total_tokens)
token_ids = torch.div(ar, K, rounding_mode='trunc')
k_ids = ar - token_ids * K  # faster than remainder
Impact: Eliminates the expensive repeat_interleave() and repeat() operations that create large intermediate tensors. Uses mathematical operations instead of memory-intensive tensor manipulations.
2. Fast Counting with unique_consecutive
pythonuniq, counts = torch.unique_consecutive(dst_sorted.long(), return_counts=True)
self.send_counts[uniq] = counts
Impact: Leverages the fact that data is already sorted to use O(N) unique_consecutive instead of O(N log N) bincount. Significantly faster for typical workloads.
3. Growable Arange Cache
pythondef _get_arange_total(self, total_tokens: int):
    if self._arange_total.numel() < total_tokens:
        new_size = max(total_tokens, int(self._arange_total.numel() * 1.5) + 1024)
        self._arange_total = torch.arange(new_size, dtype=torch.int32, device=self.device)
Impact: Amortizes the cost of arange tensor creation across multiple calls. Grows by 1.5x to minimize reallocations.
4. Single-Pass Expert Placement
pythonpos_in_expert = (pos_in_sorted - starts[local_eid]).to(torch.int64)
tgt_flat = (local_eid.to(torch.int64) * max_cap) + pos_in_expert
expert_x_flat[tgt_flat] = recv_buf_slice
Impact: Eliminates the per-expert loop. Uses advanced indexing to place all tokens in their expert buffers in a single vectorized operation.
5. Minimal Memory Allocations

No buffer zeroing on hot paths
Reuses pre-allocated buffers
Uses views and reshapes instead of copies where possible
non_blocking=True for async operations

Why This Is Faster Than Previous Versions
Algorithmic Improvements

O(N) vs O(N log N): unique_consecutive vs bincount for counting
Vectorized vs Loop-based: Single indexing operation vs per-expert loops
Mathematical vs Memory operations: Division/subtraction vs repeat_interleave

Memory Efficiency

No intermediate tensors: Avoids creating large temporary arrays
Cache-friendly access: Sorted data enables better memory locality
Reduced allocations: Growable cache and buffer reuse

GPU Utilization

Better vectorization: More operations run in parallel on GPU
Fewer kernel launches: Combined operations reduce overhead
Optimal memory access: Contiguous and coalesced memory patterns

Performance Characteristics
This implementation should be particularly fast for:

Large batch sizes: Vectorization benefits scale with size
Repeated calls: Amortized arange cache allocation cost
Sorted data patterns: unique_consecutive is very efficient
MI300X hardware: Takes advantage of large memory bandwidth and compute units

The key insight is that this code minimizes expensive operations (loops, large tensor creation, sorting) and maximizes cheap operations (mathematical computations, vectorized indexing, cache reuse). This creates a significant performance improvement over more straightforward implementations.





MI300X-Optimized AllToAll for Mixture of Experts (MoE) Models

This repository contains a high-performance, PyTorch-based implementation of the AllToAll communication primitive, specifically optimized for Mixture of Experts (MoE) models running on a multi-GPU system with 8x AMD MI300X accelerators.

The core of the implementation is the MI300XOptimizedAllToAll class, which provides an efficient mechanism to handle the "scatter" (dispatch) and "gather" (combine) operations inherent in MoE token routing.

Author: Gemini

Date: September 27, 2025

Location: Kolkata, West Bengal, India

🚀 Motive: The Need for Speed in MoE

Mixture of Experts (MoE) models achieve state-of-the-art performance by routing different input tokens to specialized "expert" sub-networks. In a distributed setting, these experts reside on different GPUs. The process of shuffling tokens between GPUs—known as an AllToAll communication—is often the primary performance bottleneck.

This code's motive is to minimize that communication overhead and make the entire process as fast as possible. It is designed to be a near-optimal PyTorch implementation, allowing the model to spend more time on computation and less time waiting for data.

✨ Key Optimizations

This implementation moves beyond naive approaches by incorporating several key optimization strategies to reduce latency and maximize throughput:

Pre-allocated Persistent Buffers: All necessary memory for sending, receiving, and expert processing is allocated once at initialization. This completely avoids the significant overhead of memory allocation in the performance-critical "hot path."

Vectorized Operations: The code avoids slow, iterative Python loops entirely. All data manipulation—sorting, counting, gathering, and scattering—is performed using highly parallelized and efficient PyTorch tensor operations.

Contiguous Memory Staging: Data is explicitly sorted and copied into contiguous memory blocks (send_buf) before communication. This is crucial for achieving maximum bandwidth during the AllToAll transfer.

Fast Counting with unique_consecutive: By first sorting tokens by their destination rank, we can use the highly efficient torch.unique_consecutive to count the number of tokens going to each GPU. This is much faster than other counting methods.

Minimal Data Copies: While some copies are fundamental to the "gather-communicate-scatter" pattern, this code minimizes them to only what is necessary, using efficient in-place operations (copy_, index_add_) wherever possible.

How It Works

The logic is split into two phases, mirroring the data flow in an MoE layer.

1. dispatch (Scatter Phase)

This function sends input tokens from their source GPU to the destination GPU where their assigned expert resides.

Determine Destination: For each token, it calculates which GPU hosts its target expert.

Prepare Metadata: It packages metadata alongside each token (source rank, source token index, etc.) to know how to send the result back.

Sort by Destination: It performs a stable sort on all tokens and their metadata based on the destination GPU. This groups all data bound for the same destination into a contiguous block.

Exchange Counts: A quick AllToAll is performed on small count tensors so every GPU knows exactly how many tokens it will receive from every other GPU.

Communicate Data: The main AllToAll operation is called to exchange the sorted token payloads and metadata between all GPUs.

Unpack Locally: Upon receiving data, the function efficiently scatters the tokens into the input buffers of the correct local experts.

2. combine (Gather Phase)

This function takes the processed results from the experts and sends them back to their original source GPUs.

Gather Valid Outputs: It collects the outputs from all local experts, discarding any unused padding.

Sort by Source: Using the stored metadata, it sorts the expert outputs based on their original source GPU.

Exchange Counts & Communicate: Similar to dispatch, it exchanges counts and then performs the main AllToAll to send the results back home.

Accumulate Final Output: On the original GPU, it receives the expert outputs, multiplies them by their corresponding gating weights, and uses index_add_ to sum the results for tokens that were sent to multiple experts (Top-K routing).

Code Structure

MI300XOptimizedAllToAll: A class that encapsulates all the buffers, state, and logic for the dispatch and combine operations.

custom_kernel(...): A wrapper function demonstrating how to use the MI300XOptimizedAllToAll class. It simulates a complete forward pass:

Instantiates the class.

Calls dispatch.

Performs a mock expert computation.

Calls combine to get the final result.

Prerequisites

PyTorch: With distributed support (torch.distributed).

Hardware: An AMD GPU environment (tested for MI300X) with ROCm.
