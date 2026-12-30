"""EP8 local UDMA validation. Run only on a drained host with torchrun."""

import os
from datetime import timedelta


def main():
    if os.environ.get("DEEPINFER_EPLB_LAYER0_ONLY") != "1" or os.environ.get("WORLD_SIZE") != "8":
        raise RuntimeError("Expected a local 8-rank torchrun with DEEPINFER_EPLB_LAYER0_ONLY=1")

    from deepinfer import PLATFORM
    import torch
    import torch.distributed as dist
    from deepinfer._C import eplb
    from deepinfer.model_executor.eplb import expert_model_parallel_shuffle_inplace_intranode
    from deepinfer.model_executor.eplb.shuffle_ops import SHUFFLE_OPS

    if not PLATFORM.is_npu or not getattr(eplb, "SUPPORTS_LAYER0_ONLY", False):
        raise RuntimeError("Rebuild the Ascend extension with Layer 0 support")
    r = int(os.environ["LOCAL_RANK"])
    torch.set_num_threads(1)
    torch.npu.set_device(r)
    deadline = timedelta(seconds=100)
    dist.init_process_group("gloo", timeout=deadline)
    ep = dist.new_group(list(range(8)), backend=PLATFORM.distributed_backend, pg_options=PLATFORM.get_distributed_options(), timeout=deadline)
    slots, layers = 16, 2
    initial = [r * 8 + i % 8 for r in range(8) for i in range(slots)]
    spread = [(i % 8) * 8 + r for r in range(8) for i in range(slots)]

    def weights(ids, layer):
        experts = torch.tensor(ids, dtype=torch.int32, device="cpu")[:, None]
        row = 73 * experts + 29 * layer + 17 * torch.arange(8192, dtype=torch.int32, device="cpu")
        return [row, (row % 241).to(torch.uint8), (row[:, :512] % 131).to(torch.bfloat16)]

    def local(layout):
        return layout[r * slots : (r + 1) * slots]

    arrays = [[x.to("npu") for x in weights(local(initial), layer)] for layer in range(layers)]
    SHUFFLE_OPS.configure_mirrors([(ep, arrays[0])])
    _, _, mirrors = SHUFFLE_OPS.create_mirror(arrays[0], ep)
    origin = torch.tensor([initial] * layers, dtype=torch.int32, device="cpu")
    for step, layout in enumerate([spread, initial, spread, initial]):
        current = torch.tensor([layout] * layers, dtype=torch.int32, device="cpu")
        expert_model_parallel_shuffle_inplace_intranode(mirrors, origin, arrays, current, ep)
        torch.npu.synchronize()
        for layer, actual in enumerate(arrays):
            for index, (a, b) in enumerate(zip(actual, weights(local(layout), layer), strict=True)):
                if not torch.equal(a.cpu(), b):
                    raise RuntimeError(f"Mismatch at rank {r} step {step} layer {layer} tensor {index}")
        origin = current
    dist.barrier()
    print(f"PASS rank={r} device=950DT intra-node EPLB netLayer=0 steps=4 layers=2 tensors=3", flush=True)
    SHUFFLE_OPS.reset()
    dist.destroy_process_group()


if __name__ == "__main__":
    main()

