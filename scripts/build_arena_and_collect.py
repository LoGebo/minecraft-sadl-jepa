"""Connect to live Minecraft 3D (`mc-jepa-bridge`), auto-build the 30x30 Arena, save preview PNG, and collect HDF5."""

from __future__ import annotations

import asyncio
from pathlib import Path

from PIL import Image

from mc_sadl_jepa.collect import collect_dataset
from mc_sadl_jepa.mc_client import MinecraftBridgeClient

ARENA_COMMANDS = Path(__file__).resolve().parent / "arena_setup_commands.mcfunction"


async def build_arena_and_preview(
    uri: str = "ws://127.0.0.1:8765",
    preview_path: str = "data/arena_preview.png",
) -> None:
    client = MinecraftBridgeClient(uri=uri, img_size=224, timeout=10.0)
    pong = await client.connect()
    print(f"[arena] Conectado a Minecraft Java: {pong}")

    lines = [
        ln.strip()
        for ln in ARENA_COMMANDS.read_text(encoding="utf-8").splitlines()
        if ln.strip() and not ln.strip().startswith("#")
    ]
    print(f"[arena] Ejecutando {len(lines)} comandos de construcción de Arena 3D...")
    for cmd in lines:
        await client.command(cmd)
        await asyncio.sleep(0.08)

    # Give Minecraft 0.5s to render newly placed blocks, then capture preview
    await asyncio.sleep(0.5)
    cap = await client.capture()
    out = Path(preview_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(cap.frame_rgb).save(out)
    print(f"[arena] Arena 3D construida! Preview guardado en: {out} | pose={cap.state.tolist()}")
    await client.close()


async def main() -> None:
    import argparse

    parser = argparse.ArgumentParser(description="Auto-build 3D Minecraft Arena and collect SADL HDF5")
    parser.add_argument("--uri", default="ws://127.0.0.1:8765")
    parser.add_argument("--output", default="data/minecraft_arena.h5")
    parser.add_argument("--episodes", type=int, default=150)
    parser.add_argument("--steps", type=int, default=240)
    parser.add_argument("--skip-collect", action="store_true", help="Only build arena + save preview PNG")
    args = parser.parse_args()

    await build_arena_and_preview(uri=args.uri)
    if not args.skip_collect:
        await collect_dataset(
            output_h5=args.output,
            num_episodes=args.episodes,
            steps_per_episode=args.steps,
            img_size=224,
            uri=args.uri,
            use_mock=False,
        )


if __name__ == "__main__":
    asyncio.run(main())
