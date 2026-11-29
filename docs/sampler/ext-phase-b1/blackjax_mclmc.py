# Reference settings for E6's check: BlackJAX's MCLMC tuning on the same
# targets laplace's mclmc fixture is tested on.
#
#   python blackjax_mclmc.py out.json   (blackjax 1.7.1, jax 0.12.1, x64)
#
# mclmc_find_L_and_step_size with its defaults (desired_energy_var 5e-4,
# l_factor 0.4, diagonal preconditioning, frac_tune 0.1/0.1/0.1), the
# isokinetic leapfrog integrator (laplace's fixture integrates with one
# gradient per step, as velocity Verlet does), num_steps = 2000. Then 2000
# steps at the tuned settings measure the energy error actually reached.
#
# `L_true_metric`: BlackJAX's own stage 3 (make_adaptation_L, unchanged),
# from its tuned state and step size but with the inverse mass matrix set
# to the target's true variances. This isolates the ESS rule from the
# metric estimate: BlackJAX's stage 2 is short (~0.13 * num_steps) and on a
# target with scales over two decades it underestimates the wide variances,
# which lengthens L.
import json, sys
import numpy as np
import jax, jax.numpy as jnp
jax.config.update("jax_enable_x64", True)
import blackjax
from blackjax.mcmc.integrators import isokinetic_velocity_verlet

D, N, SEEDS = 10, 2000, [1, 2, 3, 4, 5]
TARGETS = {
    "std_normal_10": np.ones(D),
    "diag_scales_10": np.exp(np.linspace(np.log(0.1), np.log(10.0), D)),
}

out = dict(blackjax=blackjax.__version__, jax=jax.__version__, dim=D, num_steps=N, targets={})
for name, sd in TARGETS.items():
    sd_j = jnp.asarray(sd)
    logdensity = lambda x: -0.5 * jnp.sum((x / sd_j) ** 2)
    rows = []
    for seed in SEEDS:
        key = jax.random.key(seed)
        init_key, tune_key, run_key = jax.random.split(key, 3)
        x0 = jax.random.uniform(init_key, (D,), minval=-2.0, maxval=2.0)
        state = blackjax.mcmc.mclmc.init(position=x0, logdensity_fn=logdensity, rng_key=init_key)
        kernel = blackjax.mcmc.mclmc.build_kernel(integrator=isokinetic_velocity_verlet)
        state, params, _ = blackjax.mclmc_find_L_and_step_size(
            mclmc_kernel=kernel, num_steps=N, state=state, rng_key=tune_key,
            logdensity_fn=logdensity, diagonal_preconditioning=True,
        )
        from blackjax.adaptation.mclmc_adaptation import make_adaptation_L
        exact = params._replace(inverse_mass_matrix=sd_j ** 2, L=jnp.sqrt(D))
        _, exact = make_adaptation_L(kernel, logdensity, frac=0.1, l_factor=0.4)(
            state, exact, N, jax.random.fold_in(tune_key, 3)
        )
        alg = blackjax.mclmc(logdensity, L=params.L, step_size=params.step_size,
                             inverse_mass_matrix=params.inverse_mass_matrix,
                             integrator=isokinetic_velocity_verlet)
        def one(st, k):
            st, info = alg.step(k, st)
            return st, info.energy_change
        _, de = jax.lax.scan(one, state, jax.random.split(run_key, N))
        de = np.asarray(de)
        rows.append(dict(
            seed=seed, L=float(params.L), step_size=float(params.step_size),
            L_true_metric=float(exact.L),
            inverse_mass_matrix=np.asarray(params.inverse_mass_matrix).tolist(),
            energy_var_per_dim=float(np.mean(de ** 2) / D),
        ))
        print(name, seed, rows[-1]["L"], rows[-1]["L_true_metric"], rows[-1]["step_size"], rows[-1]["energy_var_per_dim"])
    out["targets"][name] = dict(sd=sd.tolist(), runs=rows)
json.dump(out, open(sys.argv[1], "w"), indent=1)
