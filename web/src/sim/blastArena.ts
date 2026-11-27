/**
 * Pure TypeScript client-side simulation mirror for Blast Arena (blast_arena_v2).
 * 11x11 Grid multiplayer bomb arena with fixed bomb buffer, expanding cross blast rays,
 * crate destruction, powerup drops, simultaneous motion conflict resolution, and heuristic AI bot.
 */

export const BLAST_W = 11;
export const BLAST_H = 11;
export const BLAST_MAX_STEPS = 300;
export const BLAST_MAX_BOMBS = 8;
export const BOMB_FUSE_TICKS = 8;
export const BLAST_DURATION_TICKS = 2;

// Actions matching JaxMARL Discrete(6)
export const ACTION_NOOP = 0;
export const ACTION_UP = 1;
export const ACTION_DOWN = 2;
export const ACTION_LEFT = 3;
export const ACTION_RIGHT = 4;
export const ACTION_INTERACT = 5; // Place Bomb

export const ACTION_DELTAS: ReadonlyArray<[number, number]> = [
  [0, 0],
  [0, -1],
  [0, 1],
  [-1, 0],
  [1, 0],
  [0, 0],
];

// Tile IDs
export const TILE_EMPTY = 0;
export const TILE_WALL = 1;
export const TILE_CRATE = 2;
export const TILE_POWER_BOMB = 3;
export const TILE_POWER_RANGE = 4;
export const TILE_POWER_SPEED = 5;

export interface SimEvent {
  kind:
    | "pickup"
    | "place"
    | "divert"
    | "unjam"
    | "jam"
    | "craft"
    | "deliver"
    | "overdrive"
    | "zap"
    | "expire"
    | "bomb_placed"
    | "detonation"
    | "crate_destroyed"
    | "powerup_collected"
    | "player_hit"
    | "laser_fire"
    | "laser_hit"
    | "dock_progress"
    | "dock_complete"
    | "harvest"
    | "deposit"
    | "dash"
    | "shield"
    | "attack";
  x: number;
  y: number;
  value?: number;
  combo?: number;
  agentIdx?: number;
}

export interface BlastBomb {
  pos: [number, number];
  timer: number;
  range: number;
  owner: number;
  active: boolean;
}

export interface BlastArenaState {
  stepCount: number;
  grid: number[][]; // [BLAST_H][BLAST_W]
  agentPos: [[number, number], [number, number]];
  prevAgentPos: [[number, number], [number, number]];
  agentAlive: [boolean, boolean];
  agentBombsAvail: [number, number];
  agentMaxBombs: [number, number];
  agentRange: [number, number];
  agentSpeed: [number, number];
  agentScore: [number, number];
  agentKills: [number, number];
  bombs: BlastBomb[];
  blastGrid: number[][]; // [BLAST_H][BLAST_W] remaining blast ticks
  cratesDestroyed: number;
  done: boolean;
}

export function buildStaticWalls(): boolean[][] {
  const walls: boolean[][] = Array.from({ length: BLAST_H }, () =>
    Array(BLAST_W).fill(false),
  );
  for (let c = 0; c < BLAST_W; c++) {
    walls[0][c] = true;
    walls[BLAST_H - 1][c] = true;
  }
  for (let r = 0; r < BLAST_H; r++) {
    walls[r][0] = true;
    walls[r][BLAST_W - 1] = true;
  }
  for (let r = 2; r < BLAST_H - 1; r += 2) {
    for (let c = 2; c < BLAST_W - 1; c += 2) {
      walls[r][c] = true;
    }
  }
  return walls;
}

export const BLAST_WALLS = buildStaticWalls();

export function isSpawnZone(x: number, y: number): boolean {
  if (
    (x === 1 && y === 1) ||
    (x === 1 && y === 2) ||
    (x === 2 && y === 1)
  ) {
    return true;
  }
  if (
    (x === BLAST_W - 2 && y === BLAST_H - 2) ||
    (x === BLAST_W - 2 && y === BLAST_H - 3) ||
    (x === BLAST_W - 3 && y === BLAST_H - 2)
  ) {
    return true;
  }
  return false;
}

export function createBlastState(): BlastArenaState {
  const grid: number[][] = Array.from({ length: BLAST_H }, (_, r) =>
    Array.from({ length: BLAST_W }, (_, c) => {
      if (BLAST_WALLS[r][c]) return TILE_WALL;
      if (isSpawnZone(c, r)) return TILE_EMPTY;
      // Deterministic layout with 65% crate fill for exciting arcade tactical destruction
      const hash = ((r * 17 + c * 31 + 7) % 100) / 100;
      return hash < 0.65 ? TILE_CRATE : TILE_EMPTY;
    }),
  );

  const bombs: BlastBomb[] = Array.from({ length: BLAST_MAX_BOMBS }, () => ({
    pos: [0, 0],
    timer: 0,
    range: 2,
    owner: 0,
    active: false,
  }));

  const blastGrid: number[][] = Array.from({ length: BLAST_H }, () =>
    Array(BLAST_W).fill(0),
  );

  return {
    stepCount: 0,
    grid,
    agentPos: [
      [1, 1],
      [BLAST_W - 2, BLAST_H - 2],
    ],
    prevAgentPos: [
      [1, 1],
      [BLAST_W - 2, BLAST_H - 2],
    ],
    agentAlive: [true, true],
    agentBombsAvail: [1, 1],
    agentMaxBombs: [1, 1],
    agentRange: [2, 2],
    agentSpeed: [1, 1],
    agentScore: [0, 0],
    agentKills: [0, 0],
    bombs,
    blastGrid,
    cratesDestroyed: 0,
    done: false,
  };
}

export function stepBlast(
  state: BlastArenaState,
  a0: number,
  a1: number,
  concurrentBombs?: [boolean, boolean],
): { state: BlastArenaState; events: SimEvent[] } {
  const events: SimEvent[] = [];
  const next: BlastArenaState = {
    ...state,
    stepCount: state.stepCount + 1,
    grid: state.grid.map((r) => [...r]),
    agentPos: [
      [state.agentPos[0][0], state.agentPos[0][1]],
      [state.agentPos[1][0], state.agentPos[1][1]],
    ],
    prevAgentPos: [
      [state.agentPos[0][0], state.agentPos[0][1]],
      [state.agentPos[1][0], state.agentPos[1][1]],
    ],
    agentAlive: [...state.agentAlive],
    agentBombsAvail: [...state.agentBombsAvail],
    agentMaxBombs: [...state.agentMaxBombs],
    agentRange: [...state.agentRange],
    agentSpeed: [...state.agentSpeed],
    agentScore: [...state.agentScore],
    agentKills: [...state.agentKills],
    bombs: state.bombs.map((b) => ({ ...b, pos: [b.pos[0], b.pos[1]] })),
    blastGrid: state.blastGrid.map((r) => [...r]),
    cratesDestroyed: state.cratesDestroyed,
    done: state.done,
  };

  // 1. Decay active blast fire
  for (let r = 0; r < BLAST_H; r++) {
    for (let c = 0; c < BLAST_W; c++) {
      if (next.blastGrid[r][c] > 0) {
        next.blastGrid[r][c]--;
      }
    }
  }

  // 2. Bomb placement actions (supports simultaneous move + Space bomb drop!)
  const actions = [a0, a1];
  for (let i = 0; i < 2; i++) {
    const wantsBomb = actions[i] === ACTION_INTERACT || Boolean(concurrentBombs?.[i]);
    if (next.agentAlive[i] && wantsBomb && next.agentBombsAvail[i] > 0) {
      const [ax, ay] = next.agentPos[i];
      // Check if tile already has a bomb
      const alreadyHasBomb = next.bombs.some(
        (b) => b.active && b.pos[0] === ax && b.pos[1] === ay,
      );
      if (!alreadyHasBomb) {
        const slot = next.bombs.find((b) => !b.active);
        if (slot) {
          slot.active = true;
          slot.pos = [ax, ay];
          slot.timer = BOMB_FUSE_TICKS;
          slot.range = next.agentRange[i];
          slot.owner = i;
          next.agentBombsAvail[i]--;
          events.push({
            kind: "bomb_placed",
            x: ax,
            y: ay,
            agentIdx: i,
          });
        }
      }
    }
  }

  // 3. Countdown bomb fuses and trigger detonations
  const detonatingBombIndices: number[] = [];
  for (let b = 0; b < next.bombs.length; b++) {
    const bomb = next.bombs[b];
    if (bomb.active) {
      bomb.timer--;
      if (bomb.timer <= 0) {
        detonatingBombIndices.push(b);
      }
    }
  }

  // Helper to detonate a bomb and propagate cross blast
  const explodeBomb = (idx: number) => {
    const bomb = next.bombs[idx];
    if (!bomb.active) return;
    bomb.active = false;
    const [bx, by] = bomb.pos;
    const bOwner = bomb.owner;
    next.agentBombsAvail[bOwner] = Math.min(
      next.agentMaxBombs[bOwner],
      next.agentBombsAvail[bOwner] + 1,
    );
    next.blastGrid[by][bx] = BLAST_DURATION_TICKS;
    events.push({ kind: "detonation", x: bx, y: by, value: bomb.range });

    const cardDirs = [
      [0, -1],
      [0, 1],
      [-1, 0],
      [1, 0],
    ];
    for (const [dx, dy] of cardDirs) {
      for (let s = 1; s <= bomb.range; s++) {
        const nx = bx + dx * s;
        const ny = by + dy * s;
        if (nx < 0 || nx >= BLAST_W || ny < 0 || ny >= BLAST_H) break;

        const tile = next.grid[ny][nx];
        if (tile === TILE_WALL) {
          break; // Solid wall blocks blast
        }

        next.blastGrid[ny][nx] = BLAST_DURATION_TICKS;

        // Check chain detonation of other active bombs
        for (let ob = 0; ob < next.bombs.length; ob++) {
          const other = next.bombs[ob];
          if (other.active && other.pos[0] === nx && other.pos[1] === ny) {
            explodeBomb(ob);
          }
        }

        if (tile === TILE_CRATE) {
          next.grid[ny][nx] = TILE_EMPTY;
          next.cratesDestroyed++;
          next.agentScore[bOwner] += 5;
          events.push({ kind: "crate_destroyed", x: nx, y: ny, agentIdx: bOwner });

          // 45% chance to reveal a powerup
          const dropRoll = ((nx * 19 + ny * 23 + next.stepCount * 7) % 100) / 100;
          if (dropRoll < 0.15) {
            next.grid[ny][nx] = TILE_POWER_BOMB;
          } else if (dropRoll < 0.30) {
            next.grid[ny][nx] = TILE_POWER_RANGE;
          } else if (dropRoll < 0.45) {
            next.grid[ny][nx] = TILE_POWER_SPEED;
          }
          break; // Crate absorbs the rest of the ray in this direction
        }
      }
    }
  };

  for (const bIdx of detonatingBombIndices) {
    explodeBomb(bIdx);
  }

  // 4. Simultaneous motion and conflict matrix resolution
  const candPos: [[number, number], [number, number]] = [
    [next.agentPos[0][0], next.agentPos[0][1]],
    [next.agentPos[1][0], next.agentPos[1][1]],
  ];

  for (let i = 0; i < 2; i++) {
    if (!next.agentAlive[i]) continue;
    const act = actions[i];
    if (act >= ACTION_UP && act <= ACTION_RIGHT) {
      const [dx, dy] = ACTION_DELTAS[act];
      const tx = next.agentPos[i][0] + dx;
      const ty = next.agentPos[i][1] + dy;
      if (tx >= 0 && tx < BLAST_W && ty >= 0 && ty < BLAST_H) {
        const tile = next.grid[ty][tx];
        const isWalkable = tile === TILE_EMPTY || tile >= TILE_POWER_BOMB;
        // Cannot walk into active bombs unless currently on that bomb tile
        const hasBombAtTarget = next.bombs.some(
          (b) => b.active && b.pos[0] === tx && b.pos[1] === ty,
        );
        const currentlyOnBomb = next.bombs.some(
          (b) =>
            b.active &&
            b.pos[0] === next.agentPos[i][0] &&
            b.pos[1] === next.agentPos[i][1],
        );
        if (isWalkable && (!hasBombAtTarget || currentlyOnBomb)) {
          candPos[i] = [tx, ty];
        }
      }
    }
  }

  // Resolve simultaneous arrival at same tile & head-on swap conflict
  const sameTarget =
    next.agentAlive[0] &&
    next.agentAlive[1] &&
    candPos[0][0] === candPos[1][0] &&
    candPos[0][1] === candPos[1][1];

  const swapConflict =
    next.agentAlive[0] &&
    next.agentAlive[1] &&
    candPos[0][0] === next.agentPos[1][0] &&
    candPos[0][1] === next.agentPos[1][1] &&
    candPos[1][0] === next.agentPos[0][0] &&
    candPos[1][1] === next.agentPos[0][1];

  if (sameTarget || swapConflict) {
    // Both bounce back to original positions
    candPos[0] = [next.agentPos[0][0], next.agentPos[0][1]];
    candPos[1] = [next.agentPos[1][0], next.agentPos[1][1]];
  }

  next.agentPos[0] = candPos[0];
  next.agentPos[1] = candPos[1];

  // 5. Powerup collection
  for (let i = 0; i < 2; i++) {
    if (!next.agentAlive[i]) continue;
    const [ax, ay] = next.agentPos[i];
    const tile = next.grid[ay][ax];
    if (tile >= TILE_POWER_BOMB && tile <= TILE_POWER_SPEED) {
      if (tile === TILE_POWER_BOMB) {
        next.agentMaxBombs[i] = Math.min(4, next.agentMaxBombs[i] + 1);
        next.agentBombsAvail[i]++;
        next.agentScore[i] += 15;
      } else if (tile === TILE_POWER_RANGE) {
        next.agentRange[i] = Math.min(5, next.agentRange[i] + 1);
        next.agentScore[i] += 15;
      } else if (tile === TILE_POWER_SPEED) {
        next.agentSpeed[i] = Math.min(3, next.agentSpeed[i] + 1);
        next.agentScore[i] += 15;
      }
      next.grid[ay][ax] = TILE_EMPTY;
      events.push({ kind: "powerup_collected", x: ax, y: ay, value: tile, agentIdx: i });
    }
  }

  // 6. Blast hazard check & player elimination
  for (let i = 0; i < 2; i++) {
    if (next.agentAlive[i]) {
      const [ax, ay] = next.agentPos[i];
      if (next.blastGrid[ay][ax] > 0) {
        next.agentAlive[i] = false;
        const other = 1 - i;
        next.agentScore[other] += 50;
        next.agentKills[other]++;
        events.push({ kind: "player_hit", x: ax, y: ay, agentIdx: i });
      }
    }
  }

  if (!next.agentAlive[0] || !next.agentAlive[1] || next.stepCount >= BLAST_MAX_STEPS) {
    next.done = true;
  }

  return { state: next, events };
}

/**
 * Heuristic AI Bot for Blast Arena:
 * - Computes full danger hazard coverage (active blast + bombs within fuse reach)
 * - Safe haven flood-fill escape
 * - Powerup seeking & Crate/Opponent demolition
 */
export function chooseBlastPartnerAction(state: BlastArenaState, agentIdx: number): number {
  if (!state.agentAlive[agentIdx]) return ACTION_NOOP;

  const [ax, ay] = state.agentPos[agentIdx];
  const [ox, oy] = state.agentPos[1 - agentIdx];
  const oppAlive = state.agentAlive[1 - agentIdx];

  // 1. Build Danger Grid
  const danger: boolean[][] = state.blastGrid.map((r) => r.map((v) => v > 0));
  const cardDirs = [
    [0, -1],
    [0, 1],
    [-1, 0],
    [1, 0],
  ];

  for (const b of state.bombs) {
    if (b.active) {
      const [bx, by] = b.pos;
      danger[by][bx] = true;
      for (const [dx, dy] of cardDirs) {
        for (let s = 1; s <= b.range; s++) {
          const nx = bx + dx * s;
          const ny = by + dy * s;
          if (nx < 0 || nx >= BLAST_W || ny < 0 || ny >= BLAST_H) break;
          const tile = state.grid[ny][nx];
          if (tile === TILE_WALL) break;
          danger[ny][nx] = true;
          if (tile === TILE_CRATE) break;
        }
      }
    }
  }

  const isSolid = (x: number, y: number) => {
    if (x < 0 || x >= BLAST_W || y < 0 || y >= BLAST_H) return true;
    const tile = state.grid[y][x];
    if (tile === TILE_WALL || tile === TILE_CRATE) return true;
    if (state.bombs.some((b) => b.active && b.pos[0] === x && b.pos[1] === y)) {
      if (x !== ax || y !== ay) return true;
    }
    return false;
  };

  // 2. Safe Haven Evasion if currently in danger
  if (danger[ay][ax]) {
    // BFS to closest tile where danger is false and not solid
    const queue: Array<[number, number, number]> = [];
    const visited = new Set<string>();
    visited.add(`${ax},${ay}`);

    const moves: Array<[number, number, number]> = [
      [ACTION_UP, 0, -1],
      [ACTION_DOWN, 0, 1],
      [ACTION_LEFT, -1, 0],
      [ACTION_RIGHT, 1, 0],
    ];

    for (const [act, dx, dy] of moves) {
      const nx = ax + dx;
      const ny = ay + dy;
      if (!isSolid(nx, ny)) {
        if (!danger[ny][nx]) return act;
        visited.add(`${nx},${ny}`);
        queue.push([nx, ny, act]);
      }
    }

    while (queue.length > 0) {
      const [cx, cy, firstAct] = queue.shift()!;
      for (const [, dx, dy] of moves) {
        const nx = cx + dx;
        const ny = cy + dy;
        const key = `${nx},${ny}`;
        if (!visited.has(key) && !isSolid(nx, ny)) {
          if (!danger[ny][nx]) return firstAct;
          visited.add(key);
          queue.push([nx, ny, firstAct]);
        }
      }
    }
  }

  // 3. Tactical Bomb Placement check
  if (state.agentBombsAvail[agentIdx] > 0 && !danger[ay][ax]) {
    // Check if planting a bomb is useful (adjacent to crate or opponent)
    let shouldPlant = false;
    for (const [dx, dy] of cardDirs) {
      const nx = ax + dx;
      const ny = ay + dy;
      if (nx >= 0 && nx < BLAST_W && ny >= 0 && ny < BLAST_H) {
        if (state.grid[ny][nx] === TILE_CRATE) shouldPlant = true;
        if (oppAlive && nx === ox && ny === oy) shouldPlant = true;
      }
    }

    if (shouldPlant) {
      // Lookahead: ensure there is at least one escape tile reachable within fuse ticks
      let hasEscape = false;
      for (const [, dx, dy] of [
        [ACTION_UP, 0, -1],
        [ACTION_DOWN, 0, 1],
        [ACTION_LEFT, -1, 0],
        [ACTION_RIGHT, 1, 0],
      ] as Array<[number, number, number]>) {
        const nx = ax + dx;
        const ny = ay + dy;
        if (!isSolid(nx, ny)) {
          hasEscape = true;
          break;
        }
      }
      if (hasEscape) {
        return ACTION_INTERACT;
      }
    }
  }

  // 4. Powerup Collection Pathfinding
  const powerups: Array<[number, number]> = [];
  for (let r = 0; r < BLAST_H; r++) {
    for (let c = 0; c < BLAST_W; c++) {
      if (
        state.grid[r][c] >= TILE_POWER_BOMB &&
        state.grid[r][c] <= TILE_POWER_SPEED &&
        !danger[r][c]
      ) {
        powerups.push([c, r]);
      }
    }
  }

  if (powerups.length > 0) {
    const act = bfsToAnyGoal([ax, ay], powerups, isSolid, danger);
    if (act !== ACTION_NOOP) return act;
  }

  // 5. Hunt Crates or Opponent
  const targets: Array<[number, number]> = [];
  for (let r = 0; r < BLAST_H; r++) {
    for (let c = 0; c < BLAST_W; c++) {
      if (state.grid[r][c] === TILE_CRATE || (oppAlive && c === ox && r === oy)) {
        for (const [dx, dy] of cardDirs) {
          const nx = c + dx;
          const ny = r + dy;
          if (!isSolid(nx, ny) && !danger[ny][nx]) {
            targets.push([nx, ny]);
          }
        }
      }
    }
  }

  if (targets.length > 0) {
    const act = bfsToAnyGoal([ax, ay], targets, isSolid, danger);
    if (act !== ACTION_NOOP) return act;
  }

  return ACTION_NOOP;
}

function bfsToAnyGoal(
  start: [number, number],
  goals: Array<[number, number]>,
  isSolid: (x: number, y: number) => boolean,
  danger: boolean[][],
): number {
  const goalSet = new Set(goals.map(([x, y]) => `${x},${y}`));
  if (goalSet.has(`${start[0]},${start[1]}`)) return ACTION_NOOP;

  const queue: Array<[number, number, number]> = [];
  const visited = new Set<string>();
  visited.add(`${start[0]},${start[1]}`);

  const moves: Array<[number, number, number]> = [
    [ACTION_UP, 0, -1],
    [ACTION_DOWN, 0, 1],
    [ACTION_LEFT, -1, 0],
    [ACTION_RIGHT, 1, 0],
  ];

  for (const [act, dx, dy] of moves) {
    const nx = start[0] + dx;
    const ny = start[1] + dy;
    if (!isSolid(nx, ny) && !danger[ny][nx]) {
      if (goalSet.has(`${nx},${ny}`)) return act;
      visited.add(`${nx},${ny}`);
      queue.push([nx, ny, act]);
    }
  }

  while (queue.length > 0) {
    const [cx, cy, firstAct] = queue.shift()!;
    for (const [, dx, dy] of moves) {
      const nx = cx + dx;
      const ny = cy + dy;
      const key = `${nx},${ny}`;
      if (!visited.has(key) && !isSolid(nx, ny) && !danger[ny][nx]) {
        if (goalSet.has(`${nx},${ny}`)) return firstAct;
        visited.add(key);
        queue.push([nx, ny, firstAct]);
      }
    }
  }

  return ACTION_NOOP;
}
