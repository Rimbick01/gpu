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
        # no need to zero_ self.recv_counts; all_to_all_single overwrites
        dist.all_to_all_single(self.recv_counts, send_counts)
        return self.recv_counts

    def dispatch(self, x, indices):
        """Optimized dispatch following original pattern"""
        device = x.device
        N, K = indices.shape
        total_tokens = N * K
        
        # Convert to optimal dtype for MI300X
        if x.dtype != self.optimal_dtype:
            x = x.to(self.optimal_dtype, non_blocking=True)
        
        # Flatten routing - ensure consistent dtypes from the start
        flat_e = indices.reshape(-1).to(torch.int32)
        dst_rank = (flat_e // self.num_local_experts).to(torch.int32)

        # Vectorized token/k ids without repeat (faster, fewer temporaries)
        ar = torch.arange(total_tokens, device=device, dtype=torch.int32)
        token_ids = torch.div(ar, K, rounding_mode='trunc')
        k_ids = torch.remainder(ar, K)
        
        # Create metadata tensor with consistent int32 dtype
        meta_slice = self.send_meta[:total_tokens]
        meta_slice[:, 0] = flat_e
        meta_slice[:, 1] = self.rank
        meta_slice[:, 2] = token_ids
        meta_slice[:, 3] = k_ids
        meta_slice[:, 4] = 0

        # Group by destination rank - stable sort yields contiguous buckets per rank
        order = torch.argsort(dst_rank, stable=True)
        dst_sorted = dst_rank[order]
        # keep views; avoid extra contiguous unless needed
        meta_sorted = meta_slice[order]
        token_sorted = token_ids[order]
        
        # Prepare send buffer
        send_buf_slice = self.send_buf[:total_tokens]
        send_buf_slice.copy_(x[token_sorted], non_blocking=True)

        # Count tokens per destination rank - simple and reliable
        send_counts = torch.bincount(dst_sorted.long(), minlength=self.world_size)
        
        # Ensure counts are correct
        if send_counts.sum() != total_tokens:
            send_counts[-1] += total_tokens - send_counts.sum()
        
        # Copy counts (avoid zero_ + slice)
        self.send_counts.copy_(send_counts)
        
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
            recv_meta_slice.view(-1),
            meta_sorted.view(-1),
            output_split_sizes=[c * self.META_DIM for c in out_splits],
            input_split_sizes=[c * self.META_DIM for c in in_splits])

        # Distribute received tokens to local experts (fully vectorized, no Python loops)
        expert_num_tokens = torch.zeros(self.num_local_experts, dtype=torch.int32, device=device)

        if total_recv > 0:
            local_eid = (recv_meta_slice[:, 0] % self.num_local_experts).to(torch.int32)

            # Count tokens per expert and compute offsets
            expert_counts = torch.bincount(local_eid.long(), minlength=self.num_local_experts).to(torch.int32)
            expert_num_tokens.copy_(expert_counts)

            if int(expert_counts.sum().item()) > 0:
                # Rank of each token within its expert bucket (no loops)
                # 1) positions in the sorted-by-expert order
                sort_idx = torch.argsort(local_eid, stable=True)
                pos_in_sorted = torch.empty_like(sort_idx)
                pos_in_sorted[sort_idx] = torch.arange(total_recv, device=device, dtype=sort_idx.dtype)
                # 2) exclusive starts per expert
                starts = torch.zeros_like(expert_counts)
                cumsum = expert_counts.cumsum(0)
                starts[1:] = cumsum[:-1]
                # 3) position within expert for each token
                pos_in_expert = (pos_in_sorted - starts[local_eid]).to(torch.int64)

                # Target flat indices into expert buffers
                max_cap = self.max_recv  # capacity per expert
                target_flat = (local_eid.to(torch.int64) * max_cap) + pos_in_expert

                # Flatten expert buffers and scatter once (no zeroing needed)
                H = self.cfg.hidden_dim
                expert_x_flat = self.expert_x_buf.view(-1, H)
                expert_m_flat = self.expert_meta_buf.view(-1, self.META_DIM)

                expert_x_flat[target_flat] = recv_buf_slice
                expert_m_flat[target_flat] = recv_meta_slice

        return expert_num_tokens, self.expert_x_buf, self.expert_meta_buf

    def combine(self, out_tokens, weights, expert_meta, expert_y, expert_num_tokens):
        """Optimized combine following original pattern"""
        device = out_tokens.device
        max_used = int(expert_num_tokens.max().item())

        if max_used == 0:
            return out_tokens

        # Vectorized packing of valid rows (avoid Python loops)
        idx = torch.arange(max_used, device=device)
        mask = idx.unsqueeze(0) < expert_num_tokens.unsqueeze(1)  # [E_local, max_used]
        if not mask.any():
            return out_tokens

        valid_meta = expert_meta[:, :max_used][mask]
        valid_y = expert_y[:, :max_used][mask]

        if valid_meta.numel() == 0:
            return out_tokens

        # Sort by destination rank
        dst_rank = valid_meta[:, 1]
        order = torch.argsort(dst_rank, stable=True)
        send_meta = valid_meta[order]
        send_y = valid_y[order]

        # Count tokens per destination rank - simple and reliable
        send_counts = torch.bincount(dst_rank[order].long(), minlength=self.world_size)
        
        # Ensure counts are correct
        if send_counts.sum() != len(send_y):
            send_counts[-1] += len(send_y) - send_counts.sum()
        
        self.send_counts.copy_(send_counts)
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
            recv_meta_slice.view(-1),
            send_meta.view(-1),
            output_split_sizes=[c * self.META_DIM for c in out_splits],
            input_split_sizes=[c * self.META_DIM for c in in_splits])

        # Accumulate results with weights
        if total_recv > 0:
            src_token = recv_meta_slice[:, 2].long()
            src_k = recv_meta_slice[:, 3].long()
            w = weights[src_token, src_k].to(out_tokens.dtype)
            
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
