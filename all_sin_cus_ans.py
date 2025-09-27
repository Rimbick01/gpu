import torch
import torch.distributed as dist
from task import input_t, output_t

def _prefix_offsets(sizes):
    offs = [0]
    s = 0
    for v in sizes:
        s += int(v)
        offs.append(s)
    return offs  


def rccl_all_to_all_single_2d_batched(recv, send, out_splits, in_splits, pg):
    world_size = dist.get_world_size(group=pg)
    rank = dist.get_rank(group=pg)

    recv_offs = _prefix_offsets(out_splits)
    send_offs = _prefix_offsets(in_splits)

    ops = []

    for src in range(world_size):
        cnt = int(out_splits[src])
        if cnt <= 0 or src == rank:
            continue
        buf = recv.narrow(0, recv_offs[src], cnt)
        ops.append(dist.P2POp(dist.irecv, buf, src, group=pg))

    for dst in range(world_size):
        cnt = int(in_splits[dst])
        if cnt <= 0 or dst == rank:
            continue
        buf = send.narrow(0, send_offs[dst], cnt)
        ops.append(dist.P2POp(dist.isend, buf, dst, group=pg))

    scnt = int(in_splits[rank]); rcnt = int(out_splits[rank])
    if scnt > 0 and rcnt > 0:
        s = send.narrow(0, send_offs[rank], scnt)
        r = recv.narrow(0, recv_offs[rank], rcnt)
        r.copy_(s, non_blocking=False)

    if ops:
        works = dist.batch_isend_irecv(ops)  
        for w in works:
            w.wait()


def rccl_all_to_all_single_flat_batched(recv_flat, send_flat, out_splits_elems, in_splits_elems, pg):
    world_size = dist.get_world_size(group=pg)
    rank = dist.get_rank(group=pg)

    recv_offs = _prefix_offsets(out_splits_elems)
    send_offs = _prefix_offsets(in_splits_elems)

    ops = []

    for src in range(world_size):
        cnt = int(out_splits_elems[src])
        if cnt <= 0 or src == rank:
            continue
        buf = recv_flat.narrow(0, recv_offs[src], cnt)
        ops.append(dist.P2POp(dist.irecv, buf, src, group=pg))

    for dst in range(world_size):
        cnt = int(in_splits_elems[dst])
        if cnt <= 0 or dst == rank:
            continue
        buf = send_flat.narrow(0, send_offs[dst], cnt)
        ops.append(dist.P2POp(dist.isend, buf, dst, group=pg))

    scnt = int(in_splits_elems[rank]); rcnt = int(out_splits_elems[rank])
    if scnt > 0 and rcnt > 0:
        s = send_flat.narrow(0, send_offs[rank], scnt)
        r = recv_flat.narrow(0, recv_offs[rank], rcnt)
        r.copy_(s, non_blocking=False)

    if ops:
        works = dist.batch_isend_irecv(ops)
        for w in works:
            w.wait()


class MI300XOptimizedAllToAll:
    META_DIM = 5

    def __init__(self, cfg, rank, world_size):
        self.cfg = cfg
        self.rank = rank
        self.world_size = world_size
        self.num_local_experts = cfg.num_experts // world_size
        self.max_recv = cfg.max_num_tokens * world_size

        torch.cuda.set_device(rank)
        self.device = torch.device(f"cuda:{rank}")

        self.pg = dist.group.WORLD

        self._arange_total = torch.empty(0, dtype=torch.int32, device=self.device)

        self._init_buffers()

    def _init_buffers(self):
        device = self.device
        max_tokens = self.cfg.max_num_tokens * self.world_size

        self.optimal_dtype = self.cfg.in_dtype

        self.send_buf = torch.empty(max_tokens, self.cfg.hidden_dim, dtype=self.optimal_dtype, device=device)
        self.recv_buf = torch.empty(max_tokens, self.cfg.hidden_dim, dtype=self.optimal_dtype, device=device)

        self.send_meta = torch.empty(max_tokens, self.META_DIM, dtype=torch.int32, device=device)
        self.recv_meta = torch.empty(max_tokens, self.META_DIM, dtype=torch.int32, device=device)

        self.expert_x_buf = torch.empty(
            (self.num_local_experts, self.max_recv, self.cfg.hidden_dim),
            dtype=self.optimal_dtype, device=device
        )
        self.expert_meta_buf = torch.empty(
            (self.num_local_experts, self.max_recv, self.META_DIM),
            dtype=torch.int32, device=device
        )

        self.send_counts = torch.zeros(self.world_size, dtype=torch.int64, device=device)
        self.recv_counts = torch.zeros(self.world_size, dtype=torch.int64, device=device)

    def _get_arange_total(self, total_tokens: int):
        if self._arange_total.numel() < total_tokens:
            new_size = max(total_tokens, int(self._arange_total.numel() * 1.5) + 1024)
            self._arange_total = torch.arange(new_size, dtype=torch.int32, device=self.device)
        return self._arange_total[:total_tokens]

    def _exchange_counts(self, send_counts):
        send_counts = send_counts.to(torch.int64)
        dist.all_to_all_single(self.recv_counts, send_counts)  
        return self.recv_counts

    def dispatch(self, x, indices):
        device = x.device
        N, K = indices.shape
        total_tokens = N * K

        if total_tokens == 0:
            expert_num_tokens = torch.zeros(self.num_local_experts, dtype=torch.int32, device=device)
            return expert_num_tokens, self.expert_x_buf, self.expert_meta_buf

        if x.dtype != self.optimal_dtype:
            x = x.to(self.optimal_dtype, non_blocking=True)

        flat_e = indices.reshape(-1).to(torch.int32)
        dst_rank = (flat_e // self.num_local_experts).to(torch.int32)

        ar = self._get_arange_total(total_tokens)
        token_ids = torch.div(ar, K, rounding_mode='trunc')
        k_ids = ar - token_ids * K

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
        send_buf_slice.copy_(x[token_sorted], non_blocking=True)

        self.send_counts.zero_()
        uniq, counts = torch.unique_consecutive(dst_sorted.long(), return_counts=True)
        self.send_counts[uniq] = counts
        s = int(self.send_counts.sum().item())
        if s != total_tokens:
            self.send_counts[-1] += (total_tokens - s)

        dist.barrier()

        recv_counts = self._exchange_counts(self.send_counts)

        in_splits = self.send_counts.tolist()
        out_splits = recv_counts.tolist()
        total_recv = int(recv_counts.sum())

        if total_recv == 0:
            expert_num_tokens = torch.zeros(self.num_local_experts, dtype=torch.int32, device=device)
            return expert_num_tokens, self.expert_x_buf, self.expert_meta_buf

        recv_buf_slice = self.recv_buf[:total_recv]
        # try:
        rccl_all_to_all_single_2d_batched(
            recv=recv_buf_slice,
            send=send_buf_slice,
            out_splits=out_splits,
            in_splits=in_splits,
            pg=self.pg,
        )
        # except Exception:
        #     dist.all_to_all_single(recv_buf_slice, send_buf_slice,
        #                            output_split_sizes=out_splits, input_split_sizes=in_splits)

        recv_meta_slice = self.recv_meta[:total_recv]
        # try:
        rccl_all_to_all_single_flat_batched(
            recv_flat=recv_meta_slice.reshape(-1),
            send_flat=meta_sorted.reshape(-1),
            out_splits_elems=[c * self.META_DIM for c in out_splits],
            in_splits_elems=[c * self.META_DIM for c in in_splits],
            pg=self.pg,
        )
        # except Exception:
        #     dist.all_to_all_single(
        #         recv_meta_slice.reshape(-1),
        #         meta_sorted.reshape(-1),
        #         output_split_sizes=[c * self.META_DIM for c in out_splits],
        #         input_split_sizes=[c * self.META_DIM for c in in_splits],
        #     )

        expert_num_tokens = torch.zeros(self.num_local_experts, dtype=torch.int32, device=device)

        local_eid = (recv_meta_slice[:, 0] % self.num_local_experts).to(torch.int32)
        expert_counts = torch.bincount(local_eid.long(), minlength=self.num_local_experts).to(torch.int32)
        expert_num_tokens.copy_(expert_counts)

        if total_recv > 0:
            if int(expert_counts.sum().item()) > 0:
                sort_idx = torch.argsort(local_eid, stable=True)
                pos_in_sorted = torch.empty_like(sort_idx)
                pos_in_sorted[sort_idx] = torch.arange(total_recv, device=device, dtype=sort_idx.dtype)

                starts = torch.zeros_like(expert_counts)
                cumsum = expert_counts.cumsum(0)
                starts[1:] = cumsum[:-1]

                pos_in_expert = (pos_in_sorted - starts[local_eid]).to(torch.int64)

                max_cap = self.max_recv
                tgt_flat = (local_eid.to(torch.int64) * max_cap) + pos_in_expert

                H = self.cfg.hidden_dim
                expert_x_flat = self.expert_x_buf.view(-1, H)
                expert_m_flat = self.expert_meta_buf.view(-1, self.META_DIM)

                expert_x_flat[tgt_flat] = recv_buf_slice
                expert_m_flat[tgt_flat] = recv_meta_slice

        return expert_num_tokens, self.expert_x_buf, self.expert_meta_buf

    def combine(self, out_tokens, weights, expert_meta, expert_y, expert_num_tokens):
        device = out_tokens.device
        max_used = int(expert_num_tokens.max().item())
        if max_used == 0:
            return out_tokens

        idx = torch.arange(max_used, device=device)
        mask = idx.unsqueeze(0) < expert_num_tokens.unsqueeze(1)
        if not mask.any():
            return out_tokens

        valid_meta = expert_meta[:, :max_used][mask]
        valid_y = expert_y[:, :max_used][mask]
        if valid_meta.numel() == 0:
            return out_tokens

        dst_rank = valid_meta[:, 1]
        order = torch.argsort(dst_rank, stable=True)
        send_meta = valid_meta[order]
        send_y = valid_y[order]
        dst_sorted = dst_rank[order].long()

        self.send_counts.zero_()
        uniq, counts = torch.unique_consecutive(dst_sorted, return_counts=True)
        self.send_counts[uniq] = counts
        s = int(self.send_counts.sum().item())
        if s != len(send_y):
            self.send_counts[-1] += (len(send_y) - s)

        # dist.barrier()

        recv_counts = self._exchange_counts(self.send_counts)

        in_splits = self.send_counts.tolist()
        out_splits = recv_counts.tolist()
        total_recv = int(recv_counts.sum())
        if total_recv == 0:
            return out_tokens

        recv_buf_slice = self.recv_buf[:total_recv]
        recv_meta_slice = self.recv_meta[:total_recv]

        # try:
        rccl_all_to_all_single_2d_batched(
            recv=recv_buf_slice,
            send=send_y,
            out_splits=out_splits,
            in_splits=in_splits,
            pg=self.pg,
        )
        rccl_all_to_all_single_flat_batched(
            recv_flat=recv_meta_slice.reshape(-1),
            send_flat=send_meta.reshape(-1),
            out_splits_elems=[c * self.META_DIM for c in out_splits],
            in_splits_elems=[c * self.META_DIM for c in in_splits],
            pg=self.pg,
        )
        # except Exception:
        #     dist.all_to_all_single(recv_buf_slice, send_y,
        #                            output_split_sizes=out_splits, input_split_sizes=in_splits)
        #     dist.all_to_all_single(
        #         recv_meta_slice.reshape(-1),
        #         send_meta.reshape(-1),
        #         output_split_sizes=[c * self.META_DIM for c in out_splits],
        #         input_split_sizes=[c * self.META_DIM for c in in_splits],
        #     )

        if total_recv > 0:
            src_token = recv_meta_slice[:, 2].long()
            src_k = recv_meta_slice[:, 3].long()
            w = weights[src_token, src_k].to(out_tokens.dtype, non_blocking=True)

            recv_data = recv_buf_slice.to(out_tokens.dtype, non_blocking=True) \
                if recv_buf_slice.dtype != out_tokens.dtype else recv_buf_slice
            weighted_output = recv_data * w.unsqueeze(1)

            out_tokens.index_add_(0, src_token, weighted_output)
        return out_tokens


def custom_kernel(data: input_t) -> output_t:
    cfg, rank_data, rank, world_size = data
    torch.cuda.set_device(rank)

    ata = MI300XOptimizedAllToAll(cfg, rank, world_size)

    expert_num, expert_x, expert_meta = ata.dispatch(rank_data.x, rank_data.indices)
    expert_y = expert_x.to(cfg.out_dtype, non_blocking=True) * (1 + rank)

    y = torch.zeros(cfg.max_num_tokens, cfg.hidden_dim, dtype=cfg.out_dtype, device=rank_data.x.device)
    ata.combine(y, rank_data.weights, expert_meta, expert_y, expert_num)
    return y[:rank_data.num_tokens]
