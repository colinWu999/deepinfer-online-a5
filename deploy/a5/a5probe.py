import os
from datetime import timedelta

import torch
import torch_npu  # noqa: F401
from torch import distributed as dist

r = int(os.environ["LOCAL_RANK"])
torch.npu.set_device(r)
import deep_gemm  # noqa: E402

dist.init_process_group("hccl", timeout=timedelta(seconds=90))
g = dist.group.WORLD
t = torch.tensor([r + 1], device="npu", dtype=torch.float32)
dist.all_reduce(t)
assert t.item() == g.size() * (g.size() + 1) / 2
if r == 0:
    print("HCCL sum", t.item(), "loaded from", deep_gemm._C.__file__, flush=True)
h = deep_gemm._C.SymmBuffer(g.rank(), g.size(), g._get_backend(torch.device("npu")).get_hccl_comm_name(g.rank()), 2 << 20)
torch.npu.synchronize()
dist.barrier()
print(f"rank {r} UB ready {h.buffer.nbytes}", flush=True)
del h
dist.destroy_process_group()
