import torch
import torch.distributed as dist
from task import input_t, output_t


class MI300XOptimizedAllToAll:
    META_DIM = 5 

    def __init__(self, cfg, rank, world_size):
        self.cfg = cfg
        self.rank = rank
        self.world_size = world_size
        self.num_local_experts = cfg.num_experts // world_size
        self.max_recv = cfg.max_num_tokens * world_size
        
        torch.cuda.set_device(rank)
        
        try:
            torch.backends.cuda.matmul.fp32_precision = 'tf32'
            torch.backends.cudnn.conv.fp32_precision = 'tf32'
        except AttributeError:
            torch.backends.cuda.matmul.allow_tf32 = True
            torch.backends.cudnn.allow_tf32 = True
        
        torch.backends.cudnn.benchmark = True
        torch.backends.cudnn.deterministic = False
        
        self._init_buffers()

    def _init_buffers(self):
        device = torch.cuda.current_device()
        max_tokens = self.cfg.max_num_tokens * self.world_size
        
        self.optimal_dtype = torch.bfloat16 if self.cfg.in_dtype == torch.float32 else self.cfg.in_dtype
        
        self.send_buf = torch.empty(
            max_tokens, self.cfg.hidden_dim,
            dtype=self.optimal_dtype, device=device
        )
        self.recv_buf = torch.empty(
            max_tokens, self.cfg.hidden_dim,
            dtype=self.optimal_dtype, device=device
        )
        
        self.send_meta = torch.empty(
            max_tokens, self.META_DIM,
            dtype=torch.int32, device=device
        )
        self.recv_meta = torch.empty(
            max_tokens, self.META_DIM,
            dtype=torch.int32, device=device
        )
        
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
        send_counts = send_counts.to(torch.int64)
        self.recv_counts.zero_()
        dist.all_to_all_single(self.recv_counts, send_counts)
        return self.recv_counts

    def dispatch(self, x, indices):
        device = x.device
        N, K = indices.shape
        
        if x.dtype != self.optimal_dtype:
            x = x.to(self.optimal_dtype)
        
        flat_e = indices.reshape(-1).to(torch.int32)
        dst_rank = (flat_e // self.num_local_experts).to(torch.int32)
        token_ids = torch.arange(N, device=device, dtype=torch.int32).repeat_interleave(K)
        k_ids = torch.arange(K, device=device, dtype=torch.int32).repeat(N)
        
        total_tokens = N * K
        meta_slice = self.send_meta[:total_tokens]
        meta_slice[:, 0] = flat_e
        meta_slice[:, 1] = self.rank
        meta_slice[:, 2] = token_ids
        meta_slice[:, 3] = k_ids
        meta_slice[:, 4] = 0

        order = torch.argsort(dst_rank, stable=True)
        dst_sorted = dst_rank[order]
        meta_sorted = meta_slice[order]
        token_sorted = token_ids[order]
        
        send_buf_slice = self.send_buf[:total_tokens]
        send_buf_slice.copy_(x[token_sorted])

        send_counts = torch.bincount(dst_sorted.long(), minlength=self.world_size)
        
        if send_counts.sum() != total_tokens:
            send_counts[-1] += total_tokens - send_counts.sum()
        
        self.send_counts.zero_()
        self.send_counts[:len(send_counts)] = send_counts
        
        recv_counts = self._exchange_counts(self.send_counts)

        in_splits = self.send_counts.tolist()
        out_splits = recv_counts.tolist()
        total_recv = int(recv_counts.sum())

        if total_recv == 0:
            expert_num_tokens = torch.zeros(self.num_local_experts, dtype=torch.int32, device=device)
            return expert_num_tokens, self.expert_x_buf, self.expert_meta_buf

        recv_buf_slice = self.recv_buf[:total_recv]
        recv_meta_slice = self.recv_meta[:total_recv]

        dist.all_to_all_single(
            recv_buf_slice, send_buf_slice,
            output_split_sizes=out_splits,
            input_split_sizes=in_splits)

        dist.all_to_all_single(
            recv_meta_slice.view(-1),
            meta_sorted.view(-1),
            output_split_sizes=[c * self.META_DIM for c in out_splits],
            input_split_sizes=[c * self.META_DIM for c in in_splits])

        expert_num_tokens = torch.zeros(self.num_local_experts, dtype=torch.int32, device=device)
        
        self.expert_x_buf.zero_()
        self.expert_meta_buf.zero_()

        if total_recv > 0:
            global_eid = recv_meta_slice[:, 0]
            local_eid = global_eid % self.num_local_experts
            
            expert_counts = torch.bincount(local_eid.long(), minlength=self.num_local_experts)
            expert_num_tokens.copy_(expert_counts.int())
            
            # Distribute tokens to experts
            for expert_id in range(self.num_local_experts):
                mask = (local_eid == expert_id)
                count = mask.sum().item()
                
                if count > 0:
                    indices = torch.where(mask)[0]
                    self.expert_x_buf[expert_id, :count] = recv_buf_slice[indices]
                    self.expert_meta_buf[expert_id, :count] = recv_meta_slice[indices]

        return expert_num_tokens, self.expert_x_buf, self.expert_meta_buf

    def combine(self, out_tokens, weights, expert_meta, expert_y, expert_num_tokens):
        """Optimized combine following original pattern"""
        device = out_tokens.device
        E_local = self.num_local_experts
        max_used = int(expert_num_tokens.max().item())

        if max_used == 0:
            return out_tokens

        # Create mask for valid tokens
        idx = torch.arange(max_used, device=device)
        mask = idx.unsqueeze(0) < expert_num_tokens.unsqueeze(1)  # [E_local, max_used]
        
        # Extract valid metadata and outputs
        valid_meta = expert_meta[:, :max_used][mask]  # [num_valid, 5]
        valid_y = expert_y[:, :max_used][mask]        # [num_valid, hidden_dim]

        if valid_meta.shape[0] == 0:
            return out_tokens

        # Sort by destination rank
        dst_rank = valid_meta[:, 1]
        order = torch.argsort(dst_rank, stable=True)
        dst_sorted = dst_rank[order]
        send_meta = valid_meta[order]
        send_y = valid_y[order]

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
            recv_meta_slice.view(-1),
            send_meta.view(-1),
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
