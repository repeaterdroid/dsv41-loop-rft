#!/usr/bin/env python3
"""Verify a sushi-dsv41-loop-v1 adapter bundle structure, tensor norms, and optional vLLM loader."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path


def main() -> None:
    p = argparse.ArgumentParser(description="Verify sushi-dsv41-loop-v1 adapter bundle")
    p.add_argument("bundle_dir", type=Path, help="Path to extracted adapter directory")
    p.add_argument("--check-vllm-loader", action="store_true", help="Also import dsv41_loop.math_ops.load_loop_bundle")
    args = p.parse_args()

    d = args.bundle_dir
    required = [
        d / "loop.json",
        d / "entry.safetensors",
        d / "core" / "adapter.safetensors",
        d / "core" / "adapter_config.json",
        d / "coda" / "adapter.safetensors",
        d / "coda" / "adapter_config.json",
    ]
    missing = [str(x) for x in required if not x.is_file()]
    if missing:
        print("ERROR: missing required bundle files:", missing, file=sys.stderr)
        sys.exit(1)

    meta = json.loads((d / "loop.json").read_text(encoding="utf-8"))
    assert meta.get("format") == "sushi-dsv41-loop-v1", f"Unexpected format: {meta.get('format')}"
    assert "v2" not in meta, "Unexpected v2 key in pure v1 bundle"
    print(
        f"[bundle] {d.name}: format={meta['format']} control={meta.get('control')} "
        f"core={meta.get('core')} coda={meta.get('coda')} rank={meta.get('lora_rank')} scale={meta.get('lora_scale')}"
    )

    try:
        from safetensors.torch import load_file
    except ImportError:
        print("[warn] safetensors/torch not installed; skipping tensor norm inspection.")
    else:
        ent = load_file(str(d / "entry.safetensors"))
        for k in sorted(ent):
            t = ent[k].float()
            print(f"  entry[{k}]: shape={tuple(t.shape)} l2={t.norm().item():.4f} max_abs={t.abs().max().item():.5f}")
        for tag in ("core", "coda"):
            sd = load_file(str(d / tag / "adapter.safetensors"))
            a_norms = [v.float().norm().item() for k, v in sd.items() if k.endswith(".lora_a")]
            b_norms = [v.float().norm().item() for k, v in sd.items() if k.endswith(".lora_b")]
            print(
                f"  {tag}: n_tensors={len(sd)} "
                f"lora_a_mean={sum(a_norms)/max(len(a_norms),1):.4f} "
                f"lora_b_mean={sum(b_norms)/max(len(b_norms),1):.4f} "
                f"lora_b_max={max(b_norms) if b_norms else 0.0:.4f}"
            )

    if args.check_vllm_loader:
        from dsv41_loop.math_ops import load_loop_bundle

        bundle = load_loop_bundle(str(d))
        print(f"[vllm_loader] load_loop_bundle OK (control={bundle.control})")

    print("BUNDLE VERIFICATION PASSED.")


if __name__ == "__main__":
    main()
