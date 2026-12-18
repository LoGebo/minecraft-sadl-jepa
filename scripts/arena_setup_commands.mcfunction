# =============================================================================
# 30x30 3D Minecraft Java 1.21.1 Superflat Arena (ground level y = -60)
# Usage: create a Superflat Creative world (cheats ON) and run via
# `scripts/build_arena_and_collect.py --skip-collect`.
# =============================================================================

# 1. Lock time, weather, and mob spawning for clean visual dynamics
gamerule doDaylightCycle false
gamerule doWeatherCycle false
gamerule doMobSpawning false
time set noon
weather clear

# 2. Clean 30x30 grass floor (y=-61) and stone brick walls (y=-60..-57)
fill -15 -61 -15 15 -61 15 grass_block
fill -15 -60 -15 15 -50 15 air
fill -15 -60 -15 15 -57 -15 stone_bricks
fill -15 -60 15 15 -57 15 stone_bricks
fill -15 -60 -15 -15 -57 15 stone_bricks
fill 15 -60 -15 15 -57 15 stone_bricks

# 3. North (+Z) landmark: Glowing Nether Portal + invisible barrier at z=10
fill -2 -60 11 2 -56 11 obsidian
fill -1 -59 11 1 -57 11 nether_portal
fill -2 -60 10 2 -56 10 barrier

# 4. East (+X) landmark: Gold Tower
fill 10 -60 -1 11 -55 1 gold_block

# 5. West (-X) landmark: Giant Oak Tree
fill -10 -60 0 -10 -56 0 oak_log
fill -12 -56 -2 -8 -54 2 oak_leaves

# 6. South (-Z) landmark: Oak House + Chest
fill -2 -60 -12 2 -57 -9 oak_planks
fill -1 -59 -11 1 -58 -10 air
setblock 0 -60 -8 chest[facing=south]

# 7. Diagonal landmarks for unique 360-degree visual geometry
fill 8 -60 8 9 -56 9 diamond_block
fill -9 -60 -9 -8 -56 -8 redstone_block

# 8. Center player at arena origin
tp @p 0 -60 0 0 0
