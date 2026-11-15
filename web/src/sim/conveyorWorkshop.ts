/**
 * Exact TypeScript mirror of ConveyorWorkshopEnv (conveyor_workshop_v2)
 * + Built-in Smart Cooperative AI Partner.
 */

export const W_GRID_W = 10;
export const W_GRID_H = 7;
export const W_MAX_STEPS = 180;

export const ACTION_NOOP = 0;
export const ACTION_UP = 1;
export const ACTION_DOWN = 2;
export const ACTION_LEFT = 3;
export const ACTION_RIGHT = 4;
export const ACTION_INTERACT = 5;

export const ACTION_DELTAS: ReadonlyArray<[number, number]> = [
  [0, 0],
  [0, -1],
  [0, 1],
  [-1, 0],
  [1, 0],
  [0, 0],
];

// Item IDs
export const ITEM_NONE = 0;
export const ITEM_RAW_COBALT = 1;
export const ITEM_RAW_RUBY = 2;
export const ITEM_CUT_COBALT = 3;
export const ITEM_CUT_RUBY = 4;
export const ITEM_PRISM_COBALT = 5;
export const ITEM_PRISM_RUBY = 6;
export const ITEM_FUSION_CORE = 7;

// Tile IDs
export const TILE_FLOOR = 0;
export const TILE_WALL = 1;
export const TILE_BELT_EAST = 2;
export const TILE_BELT_SOUTH = 3;
export const TILE_BELT_NORTH = 4;
export const TILE_DIVERTER_TOP = 5;
export const TILE_DIVERTER_BOT = 6;
export const TILE_EXTRACTOR_COBALT = 7;
export const TILE_EXTRACTOR_RUBY = 8;
export const TILE_CUTTER_COBALT = 9;
export const TILE_CUTTER_RUBY = 10;
export const TILE_TRAY = 11;
export const TILE_INFUSER = 12;
export const TILE_DISPATCH_TOP = 13;
export const TILE_DISPATCH_BOT = 14;
export const TILE_INCINERATOR = 15;
export const TILE_OVERDRIVE_PAD = 16;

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
    | "expire";
  x: number;
  y: number;
  value?: number;
  combo?: number;
}

export interface WorkshopSimState {
  stepCount: number;
  agentPos: [[number, number], [number, number]];
  prevAgentPos: [[number, number], [number, number]];
  agentDir: [number, number];
  agentInv: [number, number];
  gridItems: number[][]; // [H][W]
  beltSlideFrom: Array<Array<[number, number] | null>>; // [H][W] smooth belt slide origin!
  diverters: [number, number];
  cutterInput: [number, number];
  cutterProg: [number, number];
  cutterJammed: [boolean, boolean];
  infuserSlots: [boolean, boolean];
  infuserProg: number;
  infuserOut: number;
  orders: [number, number];
  orderTimers: [number, number];
  overdriveTicks: number;
  overdriveCd: number;
  combo: number;
  score: number;
  deliveries: number;
  done: boolean;
}

export function buildWorkshopLayout(): { layout: number[][]; solid: boolean[][] } {
  const layout: number[][] = Array.from({ length: W_GRID_H }, () => Array(W_GRID_W).fill(TILE_FLOOR));
  for (let x = 0; x < W_GRID_W; x++) {
    layout[0][x] = TILE_WALL;
    layout[W_GRID_H - 1][x] = TILE_WALL;
  }
  for (let y = 0; y < W_GRID_H; y++) {
    layout[y][0] = TILE_WALL;
    layout[y][W_GRID_W - 1] = TILE_WALL;
  }

  layout[1][0] = TILE_EXTRACTOR_COBALT;
  layout[5][0] = TILE_EXTRACTOR_RUBY;
  layout[1][9] = TILE_DISPATCH_TOP;
  layout[5][9] = TILE_DISPATCH_BOT;
  layout[0][7] = TILE_INCINERATOR;
  layout[6][7] = TILE_OVERDRIVE_PAD;

  layout[1][1] = TILE_BELT_EAST;
  layout[1][2] = TILE_BELT_EAST;
  layout[1][3] = TILE_DIVERTER_TOP;
  layout[1][4] = TILE_BELT_EAST;

  layout[5][1] = TILE_BELT_EAST;
  layout[5][2] = TILE_BELT_EAST;
  layout[5][3] = TILE_DIVERTER_BOT;
  layout[5][4] = TILE_BELT_EAST;

  layout[2][3] = TILE_BELT_SOUTH;
  layout[3][3] = TILE_BELT_EAST;
  layout[4][3] = TILE_BELT_NORTH;

  layout[1][5] = TILE_CUTTER_COBALT;
  layout[5][5] = TILE_CUTTER_RUBY;
  layout[1][6] = TILE_TRAY;
  layout[5][6] = TILE_TRAY;
  layout[3][4] = TILE_TRAY;
  layout[3][7] = TILE_INFUSER;

  const solidSet = new Set([
    TILE_WALL,
    TILE_EXTRACTOR_COBALT,
    TILE_EXTRACTOR_RUBY,
    TILE_CUTTER_COBALT,
    TILE_CUTTER_RUBY,
    TILE_INFUSER,
    TILE_DISPATCH_TOP,
    TILE_DISPATCH_BOT,
    TILE_INCINERATOR,
    TILE_OVERDRIVE_PAD,
  ]);
  const solid = layout.map((row) => row.map((t) => solidSet.has(t)));
  return { layout, solid };
}

export const WORKSHOP_MAP = buildWorkshopLayout();

function pickOrder(): number {
  const pool = [ITEM_PRISM_COBALT, ITEM_PRISM_RUBY, ITEM_FUSION_CORE, ITEM_FUSION_CORE];
  return pool[Math.floor(Math.random() * pool.length)];
}

export function createWorkshopState(): WorkshopSimState {
  const gridItems = Array.from({ length: W_GRID_H }, () => Array(W_GRID_W).fill(ITEM_NONE));
  gridItems[1][1] = ITEM_RAW_COBALT;
  gridItems[5][1] = ITEM_RAW_RUBY;
  const beltSlideFrom = Array.from({ length: W_GRID_H }, () => Array(W_GRID_W).fill(null));

  return {
    stepCount: 0,
    agentPos: [
      [3, 2],
      [6, 4],
    ],
    prevAgentPos: [
      [3, 2],
      [6, 4],
    ],
    agentDir: [1, 4],
    agentInv: [ITEM_NONE, ITEM_NONE],
    gridItems,
    beltSlideFrom,
    diverters: [0, 0],
    cutterInput: [ITEM_NONE, ITEM_NONE],
    cutterProg: [0, 0],
    cutterJammed: [false, false],
    infuserSlots: [false, false],
    infuserProg: 0,
    infuserOut: ITEM_NONE,
    orders: [ITEM_FUSION_CORE, Math.random() < 0.5 ? ITEM_PRISM_COBALT : ITEM_PRISM_RUBY],
    orderTimers: [55, 65],
    overdriveTicks: 0,
    overdriveCd: 0,
    combo: 0,
    score: 0,
    deliveries: 0,
    done: false,
  };
}

export function stepWorkshop(
  st: WorkshopSimState,
  act0: number,
  act1: number,
): { state: WorkshopSimState; events: SimEvent[] } {
  const events: SimEvent[] = [];
  const acts: [number, number] = [act0, act1];

  const prevPos: [[number, number], [number, number]] = [
    [st.agentPos[0][0], st.agentPos[0][1]],
    [st.agentPos[1][0], st.agentPos[1][1]],
  ];
  const agentDir: [number, number] = [st.agentDir[0], st.agentDir[1]];
  const candPos: [[number, number], [number, number]] = [
    [st.agentPos[0][0], st.agentPos[0][1]],
    [st.agentPos[1][0], st.agentPos[1][1]],
  ];

  for (let i = 0; i < 2; i++) {
    const a = acts[i];
    if (a >= 1 && a <= 4) agentDir[i] = a;
    const [dx, dy] = ACTION_DELTAS[Math.max(0, Math.min(5, a))];
    const nx = Math.max(0, Math.min(W_GRID_W - 1, st.agentPos[i][0] + dx));
    const ny = Math.max(0, Math.min(W_GRID_H - 1, st.agentPos[i][1] + dy));
    if (!WORKSHOP_MAP.solid[ny][nx]) {
      candPos[i] = [nx, ny];
    }
  }
  if (candPos[1][0] === candPos[0][0] && candPos[1][1] === candPos[0][1]) {
    candPos[1] = [st.agentPos[1][0], st.agentPos[1][1]];
  }

  const grid = st.gridItems.map((r) => [...r]);
  const slide: Array<Array<[number, number] | null>> = Array.from({ length: W_GRID_H }, () =>
    Array(W_GRID_W).fill(null),
  );
  const inv: [number, number] = [st.agentInv[0], st.agentInv[1]];
  const diverters: [number, number] = [st.diverters[0], st.diverters[1]];
  const cutterInput: [number, number] = [st.cutterInput[0], st.cutterInput[1]];
  const cutterProg: [number, number] = [st.cutterProg[0], st.cutterProg[1]];
  const cutterJammed: [boolean, boolean] = [st.cutterJammed[0], st.cutterJammed[1]];
  const infSlots: [boolean, boolean] = [st.infuserSlots[0], st.infuserSlots[1]];
  let infProg = st.infuserProg;
  let infOut = st.infuserOut;
  const orders: [number, number] = [st.orders[0], st.orders[1]];
  const orderTimers: [number, number] = [st.orderTimers[0], st.orderTimers[1]];
  let overdriveTicks = st.overdriveTicks;
  let overdriveCd = st.overdriveCd;
  let combo = st.combo;
  let score = st.score;
  let deliveries = st.deliveries;

  // Contextual INTERACT
  for (let idx = 0; idx < 2; idx++) {
    if (acts[idx] !== ACTION_INTERACT) continue;
    const [ax, ay] = candPos[idx];
    const [dx, dy] = ACTION_DELTAS[agentDir[idx]];
    const fx = Math.max(0, Math.min(W_GRID_W - 1, ax + dx));
    const fy = Math.max(0, Math.min(W_GRID_H - 1, ay + dy));
    let used = false;

    const dist = (tx: number, ty: number) => Math.abs(ax - tx) + Math.abs(ay - ty);

    // (a) Unjam cutters
    if (!used && dist(5, 1) <= 1 && cutterJammed[0]) {
      cutterJammed[0] = false;
      cutterInput[0] = ITEM_NONE;
      cutterProg[0] = 0;
      events.push({ kind: "unjam", x: 5, y: 1 });
      used = true;
    }
    if (!used && dist(5, 5) <= 1 && cutterJammed[1]) {
      cutterJammed[1] = false;
      cutterInput[1] = ITEM_NONE;
      cutterProg[1] = 0;
      events.push({ kind: "unjam", x: 5, y: 5 });
      used = true;
    }

    // (b) Deliver to Dispatch Pods (9, 1) & (9, 5)
    if (!used && dist(9, 1) <= 1 && inv[idx] !== ITEM_NONE && inv[idx] === orders[0]) {
      const base = inv[idx] === ITEM_FUSION_CORE ? 25 : 12;
      const rush = orderTimers[0] >= 30 ? 6 : 0;
      const pts = base + rush + combo * 5;
      score += pts;
      deliveries += 1;
      combo = Math.min(combo + 1, 4);
      inv[idx] = ITEM_NONE;
      orders[0] = pickOrder();
      orderTimers[0] = 60;
      events.push({ kind: "deliver", x: 9, y: 1, value: pts, combo });
      used = true;
    }
    if (!used && dist(9, 5) <= 1 && inv[idx] !== ITEM_NONE && inv[idx] === orders[1]) {
      const base = inv[idx] === ITEM_FUSION_CORE ? 25 : 12;
      const rush = orderTimers[1] >= 30 ? 6 : 0;
      const pts = base + rush + combo * 5;
      score += pts;
      deliveries += 1;
      combo = Math.min(combo + 1, 4);
      inv[idx] = ITEM_NONE;
      orders[1] = pickOrder();
      orderTimers[1] = 60;
      events.push({ kind: "deliver", x: 9, y: 5, value: pts, combo });
      used = true;
    }

    // (c) Prism Infuser (7, 3)
    if (!used && dist(7, 3) <= 1) {
      if (inv[idx] === ITEM_NONE && infOut !== ITEM_NONE) {
        inv[idx] = infOut;
        infOut = ITEM_NONE;
        events.push({ kind: "pickup", x: 7, y: 3 });
        used = true;
      } else if (inv[idx] === ITEM_CUT_COBALT && !infSlots[0] && infOut === ITEM_NONE && infProg === 0) {
        infSlots[0] = true;
        inv[idx] = ITEM_NONE;
        events.push({ kind: "place", x: 7, y: 3 });
        used = true;
      } else if (inv[idx] === ITEM_CUT_RUBY && !infSlots[1] && infOut === ITEM_NONE && infProg === 0) {
        infSlots[1] = true;
        inv[idx] = ITEM_NONE;
        events.push({ kind: "place", x: 7, y: 3 });
        used = true;
      } else if (infSlots[0] !== infSlots[1] && infOut === ITEM_NONE && infProg === 0) {
        infProg = 1;
        events.push({ kind: "craft", x: 7, y: 3 });
        used = true;
      }
    }

    // (d) Manual feed into Cutters
    if (
      !used &&
      dist(5, 1) <= 1 &&
      inv[idx] === ITEM_RAW_COBALT &&
      cutterInput[0] === ITEM_NONE &&
      !cutterJammed[0]
    ) {
      cutterInput[0] = ITEM_RAW_COBALT;
      cutterProg[0] = 1;
      inv[idx] = ITEM_NONE;
      events.push({ kind: "place", x: 5, y: 1 });
      used = true;
    }
    if (
      !used &&
      dist(5, 5) <= 1 &&
      inv[idx] === ITEM_RAW_RUBY &&
      cutterInput[1] === ITEM_NONE &&
      !cutterJammed[1]
    ) {
      cutterInput[1] = ITEM_RAW_RUBY;
      cutterProg[1] = 1;
      inv[idx] = ITEM_NONE;
      events.push({ kind: "place", x: 5, y: 5 });
      used = true;
    }

    // (e) Incinerator (7, 0) & Overdrive Pad (7, 6)
    if (!used && dist(7, 0) <= 1 && inv[idx] !== ITEM_NONE) {
      inv[idx] = ITEM_NONE;
      events.push({ kind: "place", x: 7, y: 0 });
      used = true;
    }
    if (!used && dist(7, 6) <= 1 && overdriveCd === 0 && overdriveTicks === 0) {
      overdriveTicks = 14;
      overdriveCd = 32;
      events.push({ kind: "overdrive", x: 7, y: 6 });
      used = true;
    }

    // (f) Toggle Diverter Gates (3, 1) & (3, 5) when not standing on an item
    const standItem = grid[ay][ax];
    const frontItem = grid[fy][fx];
    if (!used && dist(3, 1) <= 1 && (inv[idx] !== ITEM_NONE || standItem === ITEM_NONE)) {
      diverters[0] = 1 - diverters[0];
      events.push({ kind: "divert", x: 3, y: 1 });
      used = true;
    }
    if (!used && dist(3, 5) <= 1 && (inv[idx] !== ITEM_NONE || standItem === ITEM_NONE)) {
      diverters[1] = 1 - diverters[1];
      events.push({ kind: "divert", x: 3, y: 5 });
      used = true;
    }

    // (g) Pick up / place on belts, trays, or floor
    if (!used && inv[idx] === ITEM_NONE && standItem !== ITEM_NONE) {
      inv[idx] = standItem;
      grid[ay][ax] = ITEM_NONE;
      events.push({ kind: "pickup", x: ax, y: ay });
      used = true;
    }
    if (!used && inv[idx] === ITEM_NONE && frontItem !== ITEM_NONE && !WORKSHOP_MAP.solid[fy][fx]) {
      inv[idx] = frontItem;
      grid[fy][fx] = ITEM_NONE;
      events.push({ kind: "pickup", x: fx, y: fy });
      used = true;
    }
    if (!used && inv[idx] !== ITEM_NONE && grid[ay][ax] === ITEM_NONE) {
      grid[ay][ax] = inv[idx];
      inv[idx] = ITEM_NONE;
      events.push({ kind: "place", x: ax, y: ay });
      used = true;
    }
  }

  // Machine ticks
  const speed = overdriveTicks > 0 ? 2 : 1;

  if (cutterInput[0] === ITEM_RAW_COBALT && !cutterJammed[0]) {
    cutterProg[0] = Math.min(cutterProg[0] + speed, 3);
  }
  if (cutterProg[0] >= 3 && grid[1][6] === ITEM_NONE) {
    grid[1][6] = ITEM_CUT_COBALT;
    slide[1][6] = [5, 1];
    cutterInput[0] = ITEM_NONE;
    cutterProg[0] = 0;
    events.push({ kind: "craft", x: 6, y: 1 });
  }

  if (cutterInput[1] === ITEM_RAW_RUBY && !cutterJammed[1]) {
    cutterProg[1] = Math.min(cutterProg[1] + speed, 3);
  }
  if (cutterProg[1] >= 3 && grid[5][6] === ITEM_NONE) {
    grid[5][6] = ITEM_CUT_RUBY;
    slide[5][6] = [5, 5];
    cutterInput[1] = ITEM_NONE;
    cutterProg[1] = 0;
    events.push({ kind: "craft", x: 6, y: 5 });
  }

  // Prism Infuser: auto-fuses when BOTH slots are filled, or continues solo infusion once triggered
  const bothSlots = infSlots[0] && infSlots[1];
  const anySlot = infSlots[0] || infSlots[1];
  if (infOut === ITEM_NONE && (bothSlots || (anySlot && infProg > 0))) {
    infProg = Math.min(infProg + speed, 3);
  }
  if (infProg >= 3 && infOut === ITEM_NONE) {
    infOut =
      infSlots[0] && infSlots[1]
        ? ITEM_FUSION_CORE
        : infSlots[0]
          ? ITEM_PRISM_COBALT
          : ITEM_PRISM_RUBY;
    infSlots[0] = false;
    infSlots[1] = false;
    infProg = 0;
    events.push({ kind: "craft", x: 7, y: 3 });
  }

  // Conveyor Belt Logistics (downstream -> upstream)
  const moveBelt = (sx: number, sy: number, dx: number, dy: number) => {
    if (grid[sy][sx] !== ITEM_NONE && grid[dy][dx] === ITEM_NONE) {
      grid[dy][dx] = grid[sy][sx];
      grid[sy][sx] = ITEM_NONE;
      slide[dy][dx] = [sx, sy];
    }
  };

  // Feed Cutters from (4, 1) and (4, 5)
  if (grid[1][4] !== ITEM_NONE && cutterInput[0] === ITEM_NONE && !cutterJammed[0]) {
    const incoming = grid[1][4];
    grid[1][4] = ITEM_NONE;
    if (incoming === ITEM_RAW_RUBY) {
      cutterJammed[0] = true;
      cutterInput[0] = incoming;
      events.push({ kind: "jam", x: 5, y: 1 });
    } else if (incoming === ITEM_RAW_COBALT) {
      cutterInput[0] = ITEM_RAW_COBALT;
      cutterProg[0] = 1;
    } else if (grid[1][6] === ITEM_NONE) {
      grid[1][6] = incoming;
    }
  }

  if (grid[5][4] !== ITEM_NONE && cutterInput[1] === ITEM_NONE && !cutterJammed[1]) {
    const incoming = grid[5][4];
    grid[5][4] = ITEM_NONE;
    if (incoming === ITEM_RAW_COBALT) {
      cutterJammed[1] = true;
      cutterInput[1] = incoming;
      events.push({ kind: "jam", x: 5, y: 5 });
    } else if (incoming === ITEM_RAW_RUBY) {
      cutterInput[1] = ITEM_RAW_RUBY;
      cutterProg[1] = 1;
    } else if (grid[5][6] === ITEM_NONE) {
      grid[5][6] = incoming;
    }
  }

  // Center Tray (4, 3) <- (3, 3) <- (3, 2) / (3, 4)
  moveBelt(3, 3, 4, 3);
  moveBelt(3, 2, 3, 3);
  moveBelt(3, 4, 3, 3);

  // Diverters at (3, 1) and (3, 5)
  if (diverters[0] === 0) moveBelt(3, 1, 4, 1);
  else moveBelt(3, 1, 3, 2);

  if (diverters[1] === 0) moveBelt(3, 5, 4, 5);
  else moveBelt(3, 5, 3, 4);

  moveBelt(2, 1, 3, 1);
  moveBelt(1, 1, 2, 1);
  moveBelt(2, 5, 3, 5);
  moveBelt(1, 5, 2, 5);

  // Spawn fresh ore every 4 ticks
  if ((st.stepCount % 4 === 0 || overdriveTicks > 0 && st.stepCount % 2 === 0)) {
    if (grid[1][1] === ITEM_NONE) {
      grid[1][1] = Math.random() < 0.25 ? ITEM_RAW_RUBY : ITEM_RAW_COBALT;
      slide[1][1] = [0, 1];
    }
    if (grid[5][1] === ITEM_NONE) {
      grid[5][1] = Math.random() < 0.25 ? ITEM_RAW_COBALT : ITEM_RAW_RUBY;
      slide[5][1] = [0, 5];
    }
  }

  overdriveTicks = Math.max(0, overdriveTicks - 1);
  overdriveCd = Math.max(0, overdriveCd - 1);

  for (let i = 0; i < 2; i++) {
    orderTimers[i] -= 1;
    if (orderTimers[i] <= 0) {
      combo = 0;
      orderTimers[i] = 58;
      events.push({ kind: "expire", x: 9, y: i === 0 ? 1 : 5 });
    }
  }

  const nextStep = st.stepCount + 1;
  return {
    state: {
      stepCount: nextStep,
      agentPos: candPos,
      prevAgentPos: prevPos,
      agentDir,
      agentInv: inv,
      gridItems: grid,
      beltSlideFrom: slide,
      diverters,
      cutterInput,
      cutterProg,
      cutterJammed,
      infuserSlots: infSlots,
      infuserProg: infProg,
      infuserOut: infOut,
      orders,
      orderTimers,
      overdriveTicks,
      overdriveCd,
      combo,
      score,
      deliveries,
      done: nextStep >= W_MAX_STEPS,
    },
    events,
  };
}

function bfsWorkshop(
  start: [number, number],
  goals: Array<[number, number]>,
  blockedKey: string,
): number {
  if (goals.length === 0) return ACTION_NOOP;
  const goalSet = new Set(goals.map(([x, y]) => `${x},${y}`));
  if (goalSet.has(`${start[0]},${start[1]}`)) return ACTION_NOOP;

  const moves: Array<[number, number, number]> = [
    [ACTION_UP, 0, -1],
    [ACTION_DOWN, 0, 1],
    [ACTION_LEFT, -1, 0],
    [ACTION_RIGHT, 1, 0],
  ];
  const visited = new Set<string>([`${start[0]},${start[1]}`]);
  const queue: Array<[number, number, number]> = [];

  for (const [act, dx, dy] of moves) {
    const nx = start[0] + dx;
    const ny = start[1] + dy;
    const k = `${nx},${ny}`;
    if (nx >= 0 && nx < W_GRID_W && ny >= 0 && ny < W_GRID_H && !WORKSHOP_MAP.solid[ny][nx] && k !== blockedKey) {
      if (goalSet.has(k)) return act;
      visited.add(k);
      queue.push([nx, ny, act]);
    }
  }

  while (queue.length > 0) {
    const [cx, cy, firstAct] = queue.shift()!;
    for (const [, dx, dy] of moves) {
      const nx = cx + dx;
      const ny = cy + dy;
      const k = `${nx},${ny}`;
      if (
        nx >= 0 &&
        nx < W_GRID_W &&
        ny >= 0 &&
        ny < W_GRID_H &&
        !WORKSHOP_MAP.solid[ny][nx] &&
        !visited.has(k) &&
        k !== blockedKey
      ) {
        if (goalSet.has(k)) return firstAct;
        visited.add(k);
        queue.push([nx, ny, firstAct]);
      }
    }
  }
  return ACTION_NOOP;
}

function walkableNeighbors(tx: number, ty: number): Array<[number, number]> {
  const res: Array<[number, number]> = [];
  for (const [dx, dy] of [
    [0, -1],
    [0, 1],
    [-1, 0],
    [1, 0],
  ]) {
    const nx = tx + dx;
    const ny = ty + dy;
    if (nx >= 0 && nx < W_GRID_W && ny >= 0 && ny < W_GRID_H && !WORKSHOP_MAP.solid[ny][nx]) {
      res.push([nx, ny]);
    }
  }
  return res;
}

/**
 * Smart Cooperative AI Engineer Partner for Conveyor Workshop.
 */
export function chooseWorkshopPartnerAction(st: WorkshopSimState, agentIdx: 0 | 1): number {
  const [ax, ay] = st.agentPos[agentIdx];
  const [ox, oy] = st.agentPos[1 - agentIdx];
  const blockedKey = `${ox},${oy}`;
  const held = st.agentInv[agentIdx];
  const grid = st.gridItems;

  const goAdj = (tx: number, ty: number, standOn = false): number => {
    if (standOn) {
      if (ax === tx && ay === ty) return ACTION_INTERACT;
      return bfsWorkshop([ax, ay], [[tx, ty]], blockedKey);
    }
    if (Math.abs(ax - tx) + Math.abs(ay - ty) <= 1) return ACTION_INTERACT;
    return bfsWorkshop([ax, ay], walkableNeighbors(tx, ty), blockedKey);
  };

  // 1. Deliver matching finished crystal to Dispatch Pod
  if (held !== ITEM_NONE && (held === st.orders[0] || held === st.orders[1])) {
    return held === st.orders[0] ? goAdj(9, 1) : goAdj(9, 5);
  }

  // 2. Load cut gems into Prism Infuser (7, 3)
  if (held === ITEM_CUT_COBALT || held === ITEM_CUT_RUBY) {
    const sIdx = held === ITEM_CUT_COBALT ? 0 : 1;
    if (st.infuserOut === ITEM_NONE && st.infuserProg === 0 && !st.infuserSlots[sIdx]) {
      return goAdj(7, 3);
    }
    if (st.infuserOut !== ITEM_NONE) return goAdj(7, 0);
    return ACTION_NOOP;
  }

  // 3. Feed empty cutter or incinerate excess raw ore
  if (held === ITEM_RAW_COBALT) {
    if (!st.cutterJammed[0] && st.cutterInput[0] === ITEM_NONE && grid[1][6] === ITEM_NONE) {
      return goAdj(5, 1);
    }
    return goAdj(7, 0);
  }
  if (held === ITEM_RAW_RUBY) {
    if (!st.cutterJammed[1] && st.cutterInput[1] === ITEM_NONE && grid[5][6] === ITEM_NONE) {
      return goAdj(5, 5);
    }
    return goAdj(7, 0);
  }
  if (held !== ITEM_NONE) {
    return goAdj(7, 0);
  }

  // --- Empty-handed priorities ---
  if (st.cutterJammed[0] && (agentIdx === 0 || !st.cutterJammed[1])) return goAdj(5, 1);
  if (st.cutterJammed[1]) return goAdj(5, 5);

  if (st.infuserOut !== ITEM_NONE) return goAdj(7, 3);
  const wantFusion = st.orders[0] === ITEM_FUSION_CORE || st.orders[1] === ITEM_FUSION_CORE;
  if (
    st.infuserProg === 0 &&
    st.infuserSlots[0] &&
    !st.infuserSlots[1] &&
    (st.orders[0] === ITEM_PRISM_COBALT || st.orders[1] === ITEM_PRISM_COBALT) &&
    !wantFusion
  ) {
    return goAdj(7, 3);
  }
  if (
    st.infuserProg === 0 &&
    st.infuserSlots[1] &&
    !st.infuserSlots[0] &&
    (st.orders[0] === ITEM_PRISM_RUBY || st.orders[1] === ITEM_PRISM_RUBY) &&
    !wantFusion
  ) {
    return goAdj(7, 3);
  }

  // Pick up cut gems from trays (6, 1) and (6, 5) to load Infuser (high priority!)
  if (
    grid[1][6] === ITEM_CUT_COBALT &&
    !st.infuserSlots[0] &&
    st.infuserOut === ITEM_NONE &&
    st.infuserProg === 0 &&
    (agentIdx === 0 || grid[5][6] !== ITEM_CUT_RUBY || st.infuserSlots[1])
  ) {
    return goAdj(6, 1, true);
  }
  if (
    grid[5][6] === ITEM_CUT_RUBY &&
    !st.infuserSlots[1] &&
    st.infuserOut === ITEM_NONE &&
    st.infuserProg === 0 &&
    (agentIdx === 1 || grid[1][6] !== ITEM_CUT_COBALT || st.infuserSlots[0])
  ) {
    return goAdj(6, 5, true);
  }

  // Actively route diverters when wrong-colored ore approaches gate!
  const topHasRuby = grid[1][2] === ITEM_RAW_RUBY || grid[1][3] === ITEM_RAW_RUBY;
  if ((agentIdx === 0 || oy >= 4) && topHasRuby !== (st.diverters[0] === 1)) {
    return goAdj(3, 1);
  }
  const botHasCobalt = grid[5][2] === ITEM_RAW_COBALT || grid[5][3] === ITEM_RAW_COBALT;
  if ((agentIdx === 1 || oy <= 2) && botHasCobalt !== (st.diverters[1] === 1)) {
    return goAdj(3, 5);
  }

  // Clear center diverted tray (4, 3)
  if (grid[3][4] !== ITEM_NONE) {
    return goAdj(4, 3, true);
  }

  // Trigger Overdrive Pad (7, 6) when ready
  if (st.overdriveCd === 0 && st.overdriveTicks === 0 && (st.infuserProg > 0 || st.cutterProg[0] > 0 || st.cutterProg[1] > 0)) {
    return goAdj(7, 6);
  }

  const home: [number, number] = agentIdx === 0 ? [4, 2] : [6, 4];
  return bfsWorkshop([ax, ay], [home], blockedKey);
}
