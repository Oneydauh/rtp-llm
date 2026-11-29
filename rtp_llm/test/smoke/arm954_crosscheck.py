"""Fixed-input four-way comparison. Run the functions before releasing their inputs."""
import torch


def cross(fixed_inputs, old_state, new_state, old_op, new_op):
    """One deterministic operator boundary; inputs and state are tensor tuples."""
    def run(op, state):
        args = tuple(x.detach().clone(memory_format=torch.preserve_format) for x in fixed_inputs)
        params = tuple(x.detach().clone(memory_format=torch.preserve_format) for x in state)
        with torch.inference_mode():
            y = op(*args, *params).detach().clone()
        if not torch.isfinite(y.float()).all().item():
            raise ValueError("non-finite operator result")
        return y

    def same(a, b):
        return (a.shape == b.shape and a.dtype == b.dtype
                and torch.equal(a.contiguous().reshape(-1).view(torch.uint8),
                                b.contiguous().reshape(-1).view(torch.uint8)))

    results = []
    for op in (old_op, new_op):
        for state in (old_state, new_state):
            a = run(op, state)
            if not same(a, run(op, state)):
                raise ValueError("non-repeatable operator; attribution unavailable")
            results.append(a)
    oo, on, no, nn = results
    if same(oo, on) and same(oo, no) and same(oo, nn):
        return "no_difference"
    if same(oo, no) and same(on, nn) and not same(oo, on):
        return "state"
    if same(oo, on) and same(no, nn) and not same(oo, no):
        return "execution"
    return "mixed_or_interaction"


if __name__ == "__main__":
    import argparse
    import torch.nn.functional as F
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", required=True)
    dev = parser.parse_args().device
    x = torch.tensor([[1., 3., -2.]], device=dev)
    a = torch.tensor([[1., 2., 3.], [0., -1., 5.]], device=dev)
    b = a.clone()
    b[0, 1] += 1
    shifted = lambda x, w: F.linear(x, w) + 1
    for expected, state, fn in (("no_difference", a, F.linear), ("state", b, F.linear),
                                ("execution", a, shifted), ("mixed_or_interaction", b, shifted)):
        verdict = cross((x,), (a,), (state,), F.linear, fn)
        if verdict != expected:
            raise RuntimeError((verdict, expected))
        print(dev, verdict)
