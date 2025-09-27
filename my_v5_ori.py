import torch
import torch.distributed as dist
from task import input_t, output_t


class MI300XOptimizedAllToAll:
    """
    Optimized AllToAll implementation for 8x AMD MI300X GPUs.
    Focuses on reliability first, then performance optimizations.
    """
    META_DIM = 5  # [global_expert, src_rank, src_token, src_k, pad]

    def __init__(self, cfg, rank, world_size):
        self.cfg = cfg
        self.rank = rank
        self.world_size = world_size
        self.num_local_experts = cfg.num_experts // world_size
        self.max_recv = cfg.max_num_tokens * world_size
        
        # MI300X specific device setup
        torch.cuda.set_device(rank)
        
        # # Prefer generic matmul precision control (works on ROCm/NVIDIA)
        # try:
        #     # 'high' enables reduced-precision matmul where beneficial (e.g., TF32/BF16 paths)
        #     torch.set_float32_matmul_precision('high')
        # except Exception:
        #     pass
        #
        # # Best-effort compatibility with various backends
        # try:
        #     # May be a no-op on ROCm; safe if present
        #     torch.backends.cuda.matmul.allow_tf32 = True
        # except Exception:
        #     pass
        #
        # # Guard cuDNN flags (not present on ROCm / MI300X)
        # if hasattr(torch.backends, 'cudnn'):
        #     try:
        #         torch.backends.cudnn.benchmark = True
        #         torch.backends.cudnn.deterministic = False
        #     except Exception:
        #         pass
        
        # # Memory optimization for MI300X
        # try:
        #     torch.cuda.memory.set_per_process_memory_fraction(0.90, rank)
        # except Exception:
        #     # Not all builds support memory fraction control; ignore if unavailable
        #     pass
        # 
        # Pre-allocate buffers to reduce allocation overhead
        self._init_buffers()

    def _init_buffers(self):
        """Pre-allocate persistent buffers for better performance"""
        device = torch.cuda.current_device()
        max_tokens = self.cfg.max_num_tokens * self.world_size
        
        # Use optimal dtype for MI300X
        self.optimal_dtype = torch.float8_e4m3fn if self.cfg.in_dtype == torch.float8_e4m3fn else self.cfg.in_dtype
        
        # Pre-allocate communication buffers
        self.send_buf = torch.empty(
            max_tokens, self.cfg.hidden_dim,
            dtype=self.optimal_dtype, device=device
        )
        self.recv_buf = torch.empty(
            max_tokens, self.cfg.hidden_dim,
            dtype=self.optimal_dtype, device=device
        )
        
        # Pre-allocate metadata buffers
        self.send_meta = torch.empty(
            max_tokens, self.META_DIM,
            dtype=torch.int32, device=device
        )
        self.recv_meta = torch.empty(
            max_tokens, self.META_DIM,
            dtype=torch.int32, device=device
        )
        
        # Pre-allocate expert buffers
        self.expert_x_buf = torch.empty(
            (self.num_local_experts, self.max_recv, self.cfg.hidden_dim),
            dtype=self.optimal_dtype, device=device
        )
        self.expert_meta_buf = torch.empty(
            (self.num_local_experts, self.max_recv, self.META_DIM),
            dtype=torch.int32, device=device
        )
        
        # Counting buffers
        self.send_counts = torch.zeros(self.world_size, dtype=torch.int64, device=device)
        self.recv_counts = torch.zeros(self.world_size, dtype=torch.int64, device=device)

    def _exchange_counts(self, send_counts):
        """Exchange count tensors ensuring consistent int64 dtype"""
        send_counts = send_counts.to(torch.int64)
        self.recv_counts.zero_()
        dist.all_to_all_single(self.recv_counts, send_counts)
        return self.recv_counts

    def dispatch(self, x, indices):
        """Optimized dispatch following original pattern"""
        device = x.device
        N, K = indices.shape
        
        # Convert to optimal dtype for MI300X
        if x.dtype != self.optimal_dtype:
            x = x.to(self.optimal_dtype)
        
        # Flatten routing - ensure consistent dtypes from the start
        flat_e = indices.reshape(-1).to(torch.int32)
        dst_rank = (flat_e // self.num_local_experts).to(torch.int32)
        token_ids = torch.arange(N, device=device, dtype=torch.int32).repeat_interleave(K)
        k_ids = torch.arange(K, device=device, dtype=torch.int32).repeat(N)
        
        # Create metadata tensor with consistent int32 dtype
        total_tokens = N * K
        meta_slice = self.send_meta[:total_tokens]
        meta_slice[:, 0] = flat_e
        meta_slice[:, 1] = self.rank
        meta_slice[:, 2] = token_ids
        meta_slice[:, 3] = k_ids
        meta_slice[:, 4] = 0

        # Group by destination rank - stable sort yields contiguous buckets per rank
        order = torch.argsort(dst_rank, stable=True)
        dst_sorted = dst_rank[order]
        meta_sorted = meta_slice[order].contiguous()
        token_sorted = token_ids[order]
        
        # Prepare send buffer
        send_buf_slice = self.send_buf[:total_tokens]
        send_buf_slice.copy_(x[token_sorted])

        # Count tokens per destination rank - simple and reliable
        send_counts = torch.bincount(dst_sorted.long(), minlength=self.world_size)
        
        # Ensure counts are correct
        if send_counts.sum() != total_tokens:
            # This should not happen, but if it does, fix it
            send_counts[-1] += total_tokens - send_counts.sum()
        
        self.send_counts.zero_()
        self.send_counts[:len(send_counts)] = send_counts
        
        recv_counts = self._exchange_counts(self.send_counts)

        # Convert to lists for split sizes
        in_splits = self.send_counts.tolist()
        out_splits = recv_counts.tolist()
        total_recv = int(recv_counts.sum())

        if total_recv == 0:
            # Return empty results
            expert_num_tokens = torch.zeros(self.num_local_experts, dtype=torch.int32, device=device)
            return expert_num_tokens, self.expert_x_buf, self.expert_meta_buf

        # Use pre-allocated receive buffers
        recv_buf_slice = self.recv_buf[:total_recv]
        recv_meta_slice = self.recv_meta[:total_recv]

        # Exchange data
        dist.all_to_all_single(
            recv_buf_slice, send_buf_slice,
            output_split_sizes=out_splits,
            input_split_sizes=in_splits)

        # Exchange metadata
        dist.all_to_all_single(
            recv_meta_slice.reshape(-1),
            meta_sorted.reshape(-1),
            output_split_sizes=[c * self.META_DIM for c in out_splits],
            input_split_sizes=[c * self.META_DIM for c in in_splits])

        # Distribute received tokens to local experts
        expert_num_tokens = torch.zeros(self.num_local_experts, dtype=torch.int32, device=device)

        # Pack received tokens per local expert contiguously without zeroing large buffers
        if total_recv > 0:
            global_eid = recv_meta_slice[:, 0]
            local_eid = (global_eid % self.num_local_experts).to(torch.int32)

            # Count tokens per expert and compute offsets
            expert_counts = torch.bincount(local_eid.long(), minlength=self.num_local_experts).to(torch.int32)
            expert_num_tokens.copy_(expert_counts)

            if int(expert_counts.sum().item()) > 0:
                # Stable sort by local expert to create contiguous buckets
                ord2 = torch.argsort(local_eid, stable=True)
                idx_sorted = ord2  # indices into recv_* slices
                # Exclusive prefix sum for start offsets per expert
                cumsum = expert_counts.cumsum(0)
                starts = torch.zeros_like(expert_counts)
                starts[1:] = cumsum[:-1]

                # Copy per expert in a tight loop over E_local
                for e in range(self.num_local_experts):
                    cnt = int(expert_counts[e].item())
                    if cnt == 0:
                        continue
                    s = int(starts[e].item())
                    eidx = idx_sorted[s:s+cnt]
                    self.expert_x_buf[e, :cnt].copy_(recv_buf_slice[eidx])
                    self.expert_meta_buf[e, :cnt].copy_(recv_meta_slice[eidx])

        return expert_num_tokens, self.expert_x_buf, self.expert_meta_buf

    def combine(self, out_tokens, weights, expert_meta, expert_y, expert_num_tokens):
        """Optimized combine following original pattern"""
        device = out_tokens.device
        E_local = self.num_local_experts
        max_used = int(expert_num_tokens.max().item())

        if max_used == 0:
            return out_tokens

        # Pack valid (meta, y) without boolean masks for better perf
        if int(expert_num_tokens.sum().item()) == 0:
            return out_tokens
        metas = []
        ys = []
        for e in range(E_local):
            cnt = int(expert_num_tokens[e].item())
            if cnt > 0:
                metas.append(expert_meta[e, :cnt])
                ys.append(expert_y[e, :cnt])
        send_meta = torch.cat(metas, dim=0)
        send_y = torch.cat(ys, dim=0)

        # Sort by destination rank
        dst_rank = send_meta[:, 1]
        order = torch.argsort(dst_rank, stable=True)
        dst_sorted = dst_rank[order]
        send_meta = send_meta[order].contiguous()
        send_y = send_y[order].contiguous()

        # Count tokens per destination rank - simple and reliable
        send_counts = torch.bincount(dst_sorted.long(), minlength=self.world_size)
        
        # Ensure counts are correct
        if send_counts.sum() != len(send_y):
            send_counts[-1] += len(send_y) - send_counts.sum()
        
        self.send_counts.zero_()
        self.send_counts[:len(send_counts)] = send_counts
        recv_counts = self._exchange_counts(self.send_counts)
        
        in_splits = self.send_counts.tolist()
        out_splits = recv_counts.tolist()
        total_recv = int(recv_counts.sum())

        if total_recv == 0:
            return out_tokens

        # Use pre-allocated buffers
        recv_buf_slice = self.recv_buf[:total_recv]
        recv_meta_slice = self.recv_meta[:total_recv]

        # Exchange outputs
        dist.all_to_all_single(
            recv_buf_slice, send_y,
            output_split_sizes=out_splits,
            input_split_sizes=in_splits)

        # Exchange metadata
        dist.all_to_all_single(
            recv_meta_slice.reshape(-1),
            send_meta.reshape(-1),
            output_split_sizes=[c * self.META_DIM for c in out_splits],
            input_split_sizes=[c * self.META_DIM for c in in_splits])

        # Accumulate results with weights
        if total_recv > 0:
            src_token = recv_meta_slice[:, 2].long()
            src_k = recv_meta_slice[:, 3].long()
            w = weights[src_token, src_k].to(out_tokens.dtype)
            
            # Convert recv_buf to output dtype if needed
            recv_data = recv_buf_slice.to(out_tokens.dtype) if recv_buf_slice.dtype != out_tokens.dtype else recv_buf_slice
            weighted_output = recv_data * w.unsqueeze(1)
            out_tokens.index_add_(0, src_token, weighted_output)

        return out_tokens


def custom_kernel(data: input_t) -> output_t:
    """Custom kernel following original pattern with MI300X optimizations"""
    cfg, rank_data, rank, world_size = data
    torch.cuda.set_device(rank)

    # Create optimized AllToAll instance
    ata = MI300XOptimizedAllToAll(cfg, rank, world_size)

    # Main computation following original pattern
    expert_num, expert_x, expert_meta = ata.dispatch(rank_data.x, rank_data.indices)
    
    # Expert computation (placeholder - replace with actual expert layer)
    expert_y = expert_x.to(cfg.out_dtype) * (1 + rank)
    
    # Initialize output tensor
    y = torch.zeros(
        cfg.max_num_tokens,
        cfg.hidden_dim,
        dtype=cfg.out_dtype,
        device=rank_data.x.device,
    )

    # Combine results
    ata.combine(y, rank_data.weights, expert_meta, expert_y, expert_num)

    return y[:rank_data.num_tokens]
