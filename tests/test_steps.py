"""Every implemented step agrees with Julia's runtime on real questions (needs a CUDA GPU).

uv run pytest -q
"""

import pytest
import torch

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")


@pytest.fixture(scope="module")
def engine():
    from megalaya.core import julia

    return julia.load_engine()


@pytest.fixture(scope="module")
def batches(engine):
    from megalaya.core import inputs

    return {n: inputs.fixed_batches(engine.tokenizer, n, batch=5, count=4) for n in (128, 512)}


@pytest.mark.parametrize("name", ["reference", "graphs"])
@pytest.mark.parametrize("n", [128, 512])
def test_matches_step1(engine, batches, name, n):
    from megalaya.core.backends import BACKENDS
    from megalaya.checks.check import MAX_PROB_DIFF, MIN_TOP1, compare

    logit, prob, agree = compare(BACKENDS[name](engine), BACKENDS["hf"](engine), batches[n])
    assert prob <= MAX_PROB_DIFF and agree >= MIN_TOP1, (logit, prob, agree)


def test_graph_replay_follows_new_inputs(engine, batches):
    from megalaya.core.backends import BACKENDS

    g, hf = BACKENDS["graphs"](engine), BACKENDS["hf"](engine)
    a, b = batches[128][:2]
    g.prepare(a)
    out_a = g(a).clone()
    out_b = g(b).clone()  # same captured graph, new inputs copied in
    assert not torch.equal(out_a, out_b)
    m = b["marker_mask"]
    assert torch.allclose(out_b[m], hf(b)[m], atol=0.25)


def test_roofline_counts_match_parameters():
    from megalaya.forward.roofline import work

    _, _, weight_bytes, _ = work(128)
    assert weight_bytes // 2 == 45_711_360  # 22 encoder layers + 2 head layers, no embedding
