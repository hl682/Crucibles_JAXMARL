"""CLI for Crucibles_JAXMARL v2: list, benchmark, and Godot 4 WebSocket bridge."""

from __future__ import annotations

import argparse
import time
import jax

from crucibles_jaxmarl.registry import make, registered_envs


def run_benchmark(env_id: str, num_envs: int = 1024, num_steps: int = 200) -> dict[str, float]:
    env = make(env_id)
    rng = jax.random.PRNGKey(42)

    reset_vmap = jax.jit(jax.vmap(env.reset))
    step_vmap = jax.jit(jax.vmap(env.step))

    keys = jax.random.split(rng, num_envs)
    obs, states = reset_vmap(keys)
    jax.block_until_ready(obs)

    def _scan_body(carry, _):
        r_key, st = carry
        r_key, k_act, k_step = jax.random.split(r_key, 3)
        a_keys = jax.random.split(k_act, len(env.agents))
        acts = {
            agent: jax.random.randint(a_keys[i], (num_envs,), 0, env.action_space(agent).n)
            for i, agent in enumerate(env.agents)
        }
        s_keys = jax.random.split(k_step, num_envs)
        next_obs, next_st, rews, dones, _ = step_vmap(s_keys, st, acts)
        return (r_key, next_st), rews["agent_0"]

    scan_fn = jax.jit(lambda k, s: jax.lax.scan(_scan_body, (k, s), None, length=num_steps))

    (rng, states), warmup_r = scan_fn(rng, states)
    jax.block_until_ready(warmup_r)

    t0 = time.perf_counter()
    (rng, states), rewards_trace = scan_fn(rng, states)
    jax.block_until_ready(rewards_trace)
    elapsed = time.perf_counter() - t0

    total_steps = num_envs * num_steps
    sps = total_steps / max(elapsed, 1e-9)
    print(
        f"[{env_id}] num_envs={num_envs} steps={num_steps} "
        f"total_env_steps={total_steps:,} elapsed={elapsed:.4f}s "
        f"throughput={sps:,.0f} steps/s"
    )
    return {"total_steps": float(total_steps), "elapsed_s": elapsed, "steps_per_sec": sps}


def main() -> None:
    parser = argparse.ArgumentParser(prog="crucibles", description="Crucibles_JAXMARL v2 CLI (32 Envs)")
    sub = parser.add_subparsers(dest="cmd", required=True)

    sub.add_parser("list", help="List all 32 registered JAX environments")

    bench_p = sub.add_parser("benchmark", help="Run vectorized JAX vmap+scan throughput check")
    bench_p.add_argument("--env", default="all", help="Environment ID or 'all'")
    bench_p.add_argument("--num-envs", type=int, default=1024)
    bench_p.add_argument("--steps", type=int, default=200)

    gd_p = sub.add_parser("godot-serve", help="Launch live WebSocket JAX bridge for Godot 4")
    gd_p.add_argument("--env", default="sky_sumo_3d", help="Initial environment ID")
    gd_p.add_argument("--host", default="127.0.0.1")
    gd_p.add_argument("--port", type=int, default=8765)

    args = parser.parse_args()
    if args.cmd == "list":
        for name in registered_envs():
            print(name)
    elif args.cmd == "benchmark":
        targets = registered_envs() if args.env == "all" else [args.env]
        for eid in targets:
            run_benchmark(eid, num_envs=args.num_envs, num_steps=args.steps)
    elif args.cmd == "godot-serve":
        from crucibles_jaxmarl.godot_bridge import run_godot_bridge

        run_godot_bridge(env_id=args.env, host=args.host, port=args.port)


if __name__ == "__main__":
    main()
