# BlackJAX's single-chain ESS on fixed sequences: the reference values the
# Rust port (diagnostics::ess_single) is tested against (extensions E6).
import json, sys
import numpy as np
import jax
jax.config.update("jax_enable_x64", True)
import blackjax
from blackjax.diagnostics import effective_sample_size

rng = np.random.default_rng(20261129)
cases = []
for phi in [0.9, 0.5, 0.0, -0.5]:
    for n in [50, 200, 1000]:
        x = np.zeros(n)
        e = rng.normal(size=n)
        for t in range(1, n):
            x[t] = phi * x[t - 1] + e[t]
        ess = float(np.ravel(effective_sample_size(np.asarray(x)[None, :, None]))[0])
        cases.append(dict(phi=phi, n=n, x=x.tolist(), ess=ess))
json.dump(dict(blackjax=blackjax.__version__, cases=cases), open(sys.argv[1], "w"))
for c in cases:
    print(c["phi"], c["n"], round(c["ess"], 3))
