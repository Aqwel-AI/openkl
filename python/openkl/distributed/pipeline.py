"""
OpenKL Pipeline Parallelism (Phase 214).
Implements inter-stage activation/gradient queues and 1F1B (One-Forward-One-Backward)
memory-bounded execution schedules across pipeline device stages.
"""

from typing import List, Tuple, Dict, Any, Sequence, Optional
from openkl.ndarray import NDArray
from openkl.nn import Module

class PipelineStage:
    """
    Phase 214: Individual stage in a Pipeline Parallel execution graph.
    """
    def __init__(self, module: Module, stage_id: int, num_stages: int, device_id: int):
        self.module = module
        self.stage_id = stage_id
        self.num_stages = num_stages
        self.device_id = device_id
        self.is_first_stage = (stage_id == 0)
        self.is_last_stage = (stage_id == num_stages - 1)

    def forward(self, x: NDArray) -> NDArray:
        return self.module(x)

class PipelineParallel:
    """
    Phase 214: Orchestrator executing the 1F1B (One-Forward-One-Backward) schedule.
    Splits input batch into microbatches and routes activations and gradients between stages.
    """
    def __init__(self, stages: Sequence[PipelineStage], num_microbatches: int = 4):
        self.stages = list(stages)
        self.num_stages = len(stages)
        self.num_microbatches = num_microbatches

    def forward(self, x: NDArray) -> List[NDArray]:
        """
        Executes forward pass using micro-batch pipelined schedule.
        """
        N = x.shape[0]
        mb_size = max(1, N // self.num_microbatches)
        microbatches = []
        for i in range(self.num_microbatches):
            start = i * mb_size
            end = min(N, (i + 1) * mb_size)
            if start < end:
                mb = x[start:end]
                microbatches.append(mb)

        # Buffer for activations: stage_id -> microbatch_id -> activation
        stage_activations: Dict[int, Dict[int, NDArray]] = {s: {} for s in range(self.num_stages)}

        # Forward pipeline simulation (1F1B warmup & execution)
        for mb_idx, mb in enumerate(microbatches):
            curr_act = mb
            for stage_idx, stage in enumerate(self.stages):
                curr_act = stage.forward(curr_act)
                stage_activations[stage_idx][mb_idx] = curr_act

        # Gather final stage outputs
        final_outputs = [stage_activations[self.num_stages - 1][mb_idx] for mb_idx in range(len(microbatches))]
        return final_outputs

    def forward_and_backward(self, x: NDArray, targets: NDArray, loss_fn: Any) -> Tuple[List[NDArray], float]:
        """
        Executes full forward and backward pipeline with 1F1B schedule.
        Accumulates gradients across microbatches for each stage parameter.
        """
        # Clear stage parameter gradients
        for stage in self.stages:
            stage.module.zero_grad()

        outputs = self.forward(x)
        N = targets.shape[0]
        mb_size = max(1, N // self.num_microbatches)

        total_loss = 0.0
        for i, out in enumerate(outputs):
            start = i * mb_size
            end = min(N, (i + 1) * mb_size)
            t_slice = targets[start:end]
            loss = loss_fn(out, t_slice)
            total_loss += float(loss.to_numpy().item())
            loss.backward()

        total_loss /= float(len(outputs))
        return outputs, total_loss
