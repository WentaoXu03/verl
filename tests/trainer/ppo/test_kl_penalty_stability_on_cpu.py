# Copyright 2026 Bytedance Ltd. and/or its affiliates
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Stability of the k3-family KL penalty on non-finite log-prob gaps (#891)."""

import pytest
import torch

from verl.trainer.ppo.core_algos import kl_penalty

K3_FAMILY_MODES = ["low_var_kl", "k3", "low_var_kl+", "k3+"]


@pytest.mark.parametrize("mode", K3_FAMILY_MODES)
@pytest.mark.parametrize(
    "logprob_value,ref_logprob_value",
    [
        pytest.param(-30.0, 0.0, id="large-finite-gap"),
        pytest.param(float("-inf"), 0.0, id="logprob-neg-inf"),
        pytest.param(0.0, float("-inf"), id="ref-logprob-neg-inf"),
        pytest.param(float("-inf"), float("-inf"), id="both-neg-inf"),
    ],
)
def test_kl_penalty_k3_family_stays_finite_on_extreme_gaps(mode, logprob_value, ref_logprob_value):
    """The k3 estimators must never return NaN or Inf for any log-prob pair.

    Regression for #891: ``exp(kl)`` overflowed on a large gap. #1779 clamps ``kl``
    before ``exp`` and the result afterwards, which covers large finite gaps and
    one-sided ``-inf``. It does not cover a NaN gap: ``-inf - -inf`` when both
    log-probs are ``-inf``, since ``torch.clamp`` propagates NaN. The ``+``
    straight-through variants additionally hit ``inf - inf`` in their k2 score.
    """
    logprob = torch.tensor([[logprob_value, -1.0]], requires_grad=True)
    ref_logprob = torch.tensor([[ref_logprob_value, -0.5]])

    out = kl_penalty(logprob, ref_logprob, mode)
    (grad,) = torch.autograd.grad(out.sum(), logprob)

    assert torch.isfinite(out).all()
    assert torch.isfinite(grad).all()
    assert out.abs().max() <= 10.0
    # The token next to the degenerate one is computed as usual.
    neighbour = kl_penalty(logprob.detach()[0:1, 1:2], ref_logprob[0:1, 1:2], mode)
    torch.testing.assert_close(out.detach()[0, 1], neighbour[0, 0])


@pytest.mark.parametrize("mode", K3_FAMILY_MODES)
@pytest.mark.parametrize(
    "logprob_value,ref_logprob_value",
    [
        pytest.param(float("-inf"), 0.0, id="logprob-neg-inf"),
        pytest.param(0.0, float("-inf"), id="ref-logprob-neg-inf"),
    ],
)
def test_kl_penalty_k3_family_saturates_on_one_sided_inf(mode, logprob_value, ref_logprob_value):
    """A one-sided ``-inf`` is a real, unbounded divergence. The estimator keeps the
    saturation introduced by #1779 (a finite penalty and no gradient) instead of NaN.
    """
    logprob = torch.tensor([[logprob_value]], requires_grad=True)
    ref_logprob = torch.tensor([[ref_logprob_value]])

    out = kl_penalty(logprob, ref_logprob, mode)
    (grad,) = torch.autograd.grad(out.sum(), logprob)

    assert out.item() == 10.0
    assert grad.item() == 0.0


@pytest.mark.parametrize("mode", K3_FAMILY_MODES)
def test_kl_penalty_k3_family_ignores_undefined_gap(mode):
    """When both policies assign zero probability to a token the gap is NaN
    (``-inf - -inf``). There is no divergence to measure, so the token contributes
    no penalty and no gradient rather than poisoning the whole batch.
    """
    logprob = torch.full((2, 3), float("-inf"), requires_grad=True)
    ref_logprob = torch.full((2, 3), float("-inf"))

    out = kl_penalty(logprob, ref_logprob, mode)
    (grad,) = torch.autograd.grad(out.sum(), logprob)

    assert torch.equal(out.detach(), torch.zeros_like(out))
    assert torch.equal(grad, torch.zeros_like(grad))
