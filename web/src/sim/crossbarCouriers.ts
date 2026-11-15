/**
 * Exact TypeScript mirror of CrossbarCouriersEnv (crossbar_couriers_v2)
 * + Built-in Smart Dynamic Role-Splitting Cooperative AI Partner.
 */

import {
  ACTION_DELTAS,
  ACTION_DOWN,
  ACTION_INTERACT,
  ACTION_LEFT,
  ACTION_NOOP,
  ACTION_RIGHT,
  ACTION_UP,
  SimEvent,
} from "./conveyorWorkshop";

export const C_ARENA_W = 11;
export const C_ARENA_H = 7;
export const C_MAX_STEPS = 180;

export const C_ITEM_NONE = 0;
export const C_ITEM_VOLT = 1;
export const C_ITEM_CRYO = 2;
export const C_ITEM_HOLO = 3;
export const C_ITEM_PARCEL_CYAN = 4;   // VOLT + CRYO
export const C_ITEM_PARCEL_VIOLET = 5; // CRYO + HOLO
export const C_ITEM_PARCEL_AMBER = 6;  // VOLT + HOLO

export const CTILE_FLOOR = 0;
export const CTILE_WALL = 1;
export const CTILE_DISP_VOLT = 2;
export const CTILE_DISP_CRYO = 3;
export const CTILE_DISP_HOLO = 4;
export const CTILE_PACK_TOP = 5;
export const CTILE_PACK_BOT = 6;
export const CTILE_RELAY_COUNTER = 7;
export const CTILE_CROSSBAR_TOP = 8;
export const CTILE_CROSSBAR_BOT = 9;
export const CTILE_EMP_PAD = 10;
export const CTILE_CHUTE_0 = 11;
export const CTILE_CHUTE_1 = 12;
export const CTILE_CHUTE_2 = 13;

export interface CouriersSimState {
  stepCount: number;
  agentPos: [[number, number], [number, number]];
  prevAgentPos: [[number, number], [number, number]];
  agentDir: [number, number];
  agentInv: [number, number];
  agentStun: [number, number];
  floorItems: number[][]; // [H][W], includes Relay Counter at [3][5]
  benchSlot: [number, number];
  benchOut: [number, number];
  empTimer: number;
  laserPhase: number;
  droneY: [number, number];
  prevDroneY: [number, number];
  droneVy: [number, number];
  orders: [number, number, number];
  orderTimers: [number, number, number];
  combo: number;
  score: number;
  deliveries: number;
  done: boolean;
}

export function pairToParcel(a: number, b: number): number {
  const lo = Math.min(a, b);
  const hi = Math.max(a, b);
  if (lo === C_ITEM_VOLT && hi === C_ITEM_CRYO) return C_ITEM_PARCEL_CYAN;
  if (lo === C_ITEM_CRYO && hi === C_ITEM_HOLO) return C_ITEM_PARCEL_VIOLET;
  if (lo === C_ITEM_VOLT && hi === C_ITEM_HOLO) return C_ITEM_PARCEL_AMBER;
  return C_ITEM_NONE;
}

export const PARCEL_RECIPES: Record<number, [number, number]> = {
  [C_ITEM_PARCEL_CYAN]: [C_ITEM_VOLT, C_ITEM_CRYO],
  [C_ITEM_PARCEL_VIOLET]: [C_ITEM_CRYO, C_ITEM_HOLO],
  [C_ITEM_PARCEL_AMBER]: [C_ITEM_VOLT, C_ITEM_HOLO],
};

export function buildArenaLayout(): { layout: number[][]; solid: boolean[][] } {
  const layout: number[][] = Array.from({ length: C_ARENA_H }, () => Array(C_ARENA_W).fill(CTILE_FLOOR));
  for (let x = 0; x < C_ARENA_W; x++) {
    layout[0][x] = CTILE_WALL;
    layout[C_ARENA_H - 1][x] = CTILE_WALL;
  }
  for (let y = 0; y < C_ARENA_H; y++) {
    layout[y][0] = CTILE_WALL;
    layout[y][C_ARENA_W - 1] = CTILE_WALL;
    layout[y][5] = CTILE_WALL;
  }

  layout[1][5] = CTILE_CROSSBAR_TOP;
  layout[3][5] = CTILE_RELAY_COUNTER;
  layout[5][5] = CTILE_CROSSBAR_BOT;

  layout[1][0] = CTILE_DISP_VOLT;
  layout[3][0] = CTILE_DISP_CRYO;
  layout[5][0] = CTILE_DISP_HOLO;

  layout[2][2] = CTILE_PACK_TOP;
  layout[4][2] = CTILE_PACK_BOT;

  layout[1][3] = CTILE_EMP_PAD;
  layout[5][7] = CTILE_EMP_PAD;

  layout[1][10] = CTILE_CHUTE_0;
  layout[3][10] = CTILE_CHUTE_1;
  layout[5][10] = CTILE_CHUTE_2;

  const solidSet = new Set([
    CTILE_WALL,
    CTILE_DISP_VOLT,
    CTILE_DISP_CRYO,
    CTILE_DISP_HOLO,
    CTILE_PACK_TOP,
    CTILE_PACK_BOT,
    CTILE_RELAY_COUNTER,
    CTILE_CHUTE_0,
    CTILE_CHUTE_1,
    CTILE_CHUTE_2,
  ]);
  const solid = layout.map((row) => row.map((t) => solidSet.has(t)));
  return { layout, solid };
}

export const ARENA_MAP = buildArenaLayout();

function randomParcel(): number {
  const choices = [C_ITEM_PARCEL_CYAN, C_ITEM_PARCEL_VIOLET, C_ITEM_PARCEL_AMBER];
  return choices[Math.floor(Math.random() * choices.length)];
}

export function createCouriersState(): CouriersSimState {
  return {
    stepCount: 0,
    agentPos: [
      [2, 3],
      [8, 3],
    ],
    prevAgentPos: [
      [2, 3],
      [8, 3],
    ],
    agentDir: [3, 4],
    agentInv: [C_ITEM_NONE, C_ITEM_NONE],
    agentStun: [0, 0],
    floorItems: Array.from({ length: C_ARENA_H }, () => Array(C_ARENA_W).fill(C_ITEM_NONE)),
    benchSlot: [C_ITEM_NONE, C_ITEM_NONE],
    benchOut: [C_ITEM_NONE, C_ITEM_NONE],
    empTimer: 0,
    laserPhase: 4,
    droneY: [1, 5],
    prevDroneY: [1, 5],
    droneVy: [1, -1],
    orders: [C_ITEM_PARCEL_CYAN, C_ITEM_PARCEL_VIOLET, C_ITEM_PARCEL_AMBER],
    orderTimers: [48, 56, 64],
    combo: 0,
    score: 0,
    deliveries: 0,
    done: false,
  };
}

export function stepCouriers(
  st: CouriersSimState,
  act0: number,
  act1: number,
): { state: CouriersSimState; events: SimEvent[] } {
  const events: SimEvent[] = [];
  const rawActs: [number, number] = [act0, act1];
  const effActs: [number, number] = [
    st.agentStun[0] > 0 ? ACTION_NOOP : rawActs[0],
    st.agentStun[1] > 0 ? ACTION_NOOP : rawActs[1],
  ];
  const agentStun: [number, number] = [
    Math.max(0, st.agentStun[0] - 1),
    Math.max(0, st.agentStun[1] - 1),
  ];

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
    const a = effActs[i];
    if (a >= 1 && a <= 4) agentDir[i] = a;
    const [dx, dy] = ACTION_DELTAS[Math.max(0, Math.min(5, a))];
    const nx = Math.max(0, Math.min(C_ARENA_W - 1, st.agentPos[i][0] + dx));
    const ny = Math.max(0, Math.min(C_ARENA_H - 1, st.agentPos[i][1] + dy));
    if (!ARENA_MAP.solid[ny][nx]) {
      candPos[i] = [nx, ny];
    }
  }
  if (candPos[1][0] === candPos[0][0] && candPos[1][1] === candPos[0][1]) {
    candPos[1] = [st.agentPos[1][0], st.agentPos[1][1]];
  }

  // Walkable EMP Pads at (3, 1) & (7, 5)
  const onEmp0 = (candPos[0][0] === 3 && candPos[0][1] === 1) || (candPos[0][0] === 7 && candPos[0][1] === 5);
  const onEmp1 = (candPos[1][0] === 3 && candPos[1][1] === 1) || (candPos[1][0] === 7 && candPos[1][1] === 5);
  const prevEmp = st.empTimer;
  const empTimer = onEmp0 || onEmp1 ? 8 : Math.max(0, st.empTimer - 1);
  if ((onEmp0 || onEmp1) && prevEmp <= 1) {
    events.push({ kind: "overdrive", x: onEmp0 ? candPos[0][0] : candPos[1][0], y: onEmp0 ? candPos[0][1] : candPos[1][1] });
  }

  const inv: [number, number] = [st.agentInv[0], st.agentInv[1]];
  const floor = st.floorItems.map((r) => [...r]);
  const benchSlot: [number, number] = [st.benchSlot[0], st.benchSlot[1]];
  const benchOut: [number, number] = [st.benchOut[0], st.benchOut[1]];
  const orders: [number, number, number] = [st.orders[0], st.orders[1], st.orders[2]];
  const orderTimers: [number, number, number] = [st.orderTimers[0], st.orderTimers[1], st.orderTimers[2]];
  let combo = st.combo;
  let score = st.score;
  let deliveries = st.deliveries;

  const chuteYs = [1, 3, 5];

  // Contextual INTERACT
  for (let idx = 0; idx < 2; idx++) {
    if (effActs[idx] !== ACTION_INTERACT) continue;
    const [ax, ay] = candPos[idx];
    const [dx, dy] = ACTION_DELTAS[agentDir[idx]];
    const fx = Math.max(0, Math.min(C_ARENA_W - 1, ax + dx));
    const fy = Math.max(0, Math.min(C_ARENA_H - 1, ay + dy));
    const dist = (tx: number, ty: number) => Math.abs(ax - tx) + Math.abs(ay - ty);
    let used = false;

    // (a) Dispensers (0, 1), (0, 3), (0, 5)
    if (!used && inv[idx] === C_ITEM_NONE && dist(0, 1) <= 1) {
      inv[idx] = C_ITEM_VOLT;
      events.push({ kind: "pickup", x: 0, y: 1 });
      used = true;
    }
    if (!used && inv[idx] === C_ITEM_NONE && dist(0, 3) <= 1) {
      inv[idx] = C_ITEM_CRYO;
      events.push({ kind: "pickup", x: 0, y: 3 });
      used = true;
    }
    if (!used && inv[idx] === C_ITEM_NONE && dist(0, 5) <= 1) {
      inv[idx] = C_ITEM_HOLO;
      events.push({ kind: "pickup", x: 0, y: 5 });
      used = true;
    }

    // (b) Packing Benches (2, 2) & (2, 4)
    const benches: Array<[number, number, number]> = [
      [0, 2, 2],
      [1, 2, 4],
    ];
    for (const [bIdx, bx, by] of benches) {
      if (used || dist(bx, by) > 1) continue;
      if (inv[idx] === C_ITEM_NONE && benchOut[bIdx] !== C_ITEM_NONE) {
        inv[idx] = benchOut[bIdx];
        benchOut[bIdx] = C_ITEM_NONE;
        events.push({ kind: "pickup", x: bx, y: by });
        used = true;
      } else if (inv[idx] >= C_ITEM_VOLT && inv[idx] <= C_ITEM_HOLO) {
        if (benchSlot[bIdx] === C_ITEM_NONE && benchOut[bIdx] === C_ITEM_NONE) {
          benchSlot[bIdx] = inv[idx];
          inv[idx] = C_ITEM_NONE;
          events.push({ kind: "place", x: bx, y: by });
          used = true;
        } else if (benchSlot[bIdx] !== C_ITEM_NONE && benchSlot[bIdx] !== inv[idx] && benchOut[bIdx] === C_ITEM_NONE) {
          benchOut[bIdx] = pairToParcel(benchSlot[bIdx], inv[idx]);
          benchSlot[bIdx] = C_ITEM_NONE;
          inv[idx] = C_ITEM_NONE;
          events.push({ kind: "craft", x: bx, y: by });
          used = true;
        }
      }
    }

    // (c) Center Relay Counter (5, 3) -> floor[3][5]
    if (!used && dist(5, 3) <= 1) {
      if (inv[idx] === C_ITEM_NONE && floor[3][5] !== C_ITEM_NONE) {
        inv[idx] = floor[3][5];
        floor[3][5] = C_ITEM_NONE;
        events.push({ kind: "pickup", x: 5, y: 3 });
        used = true;
      } else if (inv[idx] !== C_ITEM_NONE && floor[3][5] === C_ITEM_NONE) {
        floor[3][5] = inv[idx];
        inv[idx] = C_ITEM_NONE;
        events.push({ kind: "place", x: 5, y: 3 });
        used = true;
      }
    }

    // (d) Deliver to Right Chutes (10, 1), (10, 3), (10, 5)
    for (let cIdx = 0; cIdx < 3; cIdx++) {
      const cy = chuteYs[cIdx];
      if (!used && dist(10, cy) <= 1 && inv[idx] === orders[cIdx]) {
        const rush = orderTimers[cIdx] >= 25 ? 5 : 0;
        const pts = 15 + rush + combo * 4;
        score += pts;
        deliveries += 1;
        combo = Math.min(combo + 1, 4);
        inv[idx] = C_ITEM_NONE;
        orders[cIdx] = randomParcel();
        orderTimers[cIdx] = 54;
        events.push({ kind: "deliver", x: 10, y: cy, value: pts, combo });
        used = true;
      }
    }

    // (e) Floor pickup / drop
    if (!used && inv[idx] === C_ITEM_NONE && floor[ay][ax] !== C_ITEM_NONE) {
      inv[idx] = floor[ay][ax];
      floor[ay][ax] = C_ITEM_NONE;
      events.push({ kind: "pickup", x: ax, y: ay });
      used = true;
    }
    if (!used && inv[idx] !== C_ITEM_NONE && !ARENA_MAP.solid[fy][fx] && floor[fy][fx] === C_ITEM_NONE) {
      floor[fy][fx] = inv[idx];
      inv[idx] = C_ITEM_NONE;
      events.push({ kind: "place", x: fx, y: fy });
      used = true;
    }
  }

  // Advance Laser Crossbars & Patrol Sweep Drones
  const laserPhase = (st.laserPhase + 1) % 8;
  const laserActive = laserPhase < 3 && empTimer === 0;

  const prevDroneY: [number, number] = [st.droneY[0], st.droneY[1]];
  const droneY: [number, number] = [st.droneY[0], st.droneY[1]];
  const droneVy: [number, number] = [st.droneVy[0], st.droneVy[1]];
  if ((st.stepCount + 1) % 3 === 0 && empTimer === 0) {
    for (let d = 0; d < 2; d++) {
      const ny = droneY[d] + droneVy[d];
      if (ny < 1) {
        droneVy[d] = 1;
        droneY[d] = 1;
      } else if (ny > 5) {
        droneVy[d] = -1;
        droneY[d] = 5;
      } else {
        droneY[d] = ny;
      }
    }
  }

  for (let idx = 0; idx < 2; idx++) {
    const [ax, ay] = candPos[idx];
    const inLaser = laserActive && ax === 5 && (ay === 1 || ay === 5);
    const hitDrone0 = empTimer === 0 && ax === 4 && ay === droneY[0];
    const hitDrone1 = empTimer === 0 && ax === 6 && ay === droneY[1];
    if (inLaser || hitDrone0 || hitDrone1) {
      agentStun[idx] = 2;
      if (ax === 5) candPos[idx][0] = idx === 0 ? 4 : 6;
      events.push({ kind: "zap", x: ax, y: ay });
    }
  }

  for (let i = 0; i < 3; i++) {
    orderTimers[i] -= 1;
    if (orderTimers[i] <= 0) {
      combo = 0;
      orderTimers[i] = 54;
      events.push({ kind: "expire", x: 10, y: chuteYs[i] });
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
      agentStun,
      floorItems: floor,
      benchSlot,
      benchOut,
      empTimer,
      laserPhase,
      droneY,
      prevDroneY,
      droneVy,
      orders,
      orderTimers,
      combo,
      score,
      deliveries,
      done: nextStep >= C_MAX_STEPS,
    },
    events,
  };
}

function bfsArena(
  start: [number, number],
  goals: Array<[number, number]>,
  blocked: Set<string>,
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
    if (nx >= 0 && nx < C_ARENA_W && ny >= 0 && ny < C_ARENA_H && !ARENA_MAP.solid[ny][nx] && !blocked.has(k)) {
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
        nx < C_ARENA_W &&
        ny >= 0 &&
        ny < C_ARENA_H &&
        !ARENA_MAP.solid[ny][nx] &&
        !visited.has(k) &&
        !blocked.has(k)
      ) {
        if (goalSet.has(k)) return firstAct;
        visited.add(k);
        queue.push([nx, ny, firstAct]);
      }
    }
  }
  return ACTION_NOOP;
}

function arenaNeighbors(tx: number, ty: number, side?: "left" | "right"): Array<[number, number]> {
  const res: Array<[number, number]> = [];
  for (const [dx, dy] of [
    [0, -1],
    [0, 1],
    [-1, 0],
    [1, 0],
  ]) {
    const nx = tx + dx;
    const ny = ty + dy;
    if (nx >= 0 && nx < C_ARENA_W && ny >= 0 && ny < C_ARENA_H && !ARENA_MAP.solid[ny][nx]) {
      if (side === "left" && nx >= 5) continue;
      if (side === "right" && nx <= 5) continue;
      res.push([nx, ny]);
    }
  }
  return res;
}

/**
 * Dynamic Role-Splitting Smart Cooperative AI Partner for Crossbar Couriers.
 * Automatically adapts to wherever the human player moves!
 */
export function chooseCouriersPartnerAction(st: CouriersSimState, agentIdx: 0 | 1): number {
  const [ax, ay] = st.agentPos[agentIdx];
  const [ox, oy] = st.agentPos[1 - agentIdx];
  const held = st.agentInv[agentIdx];

  const blocked = new Set<string>([`${ox},${oy}`]);
  if (st.empTimer === 0) {
    blocked.add(`4,${st.droneY[0]}`);
    blocked.add(`6,${st.droneY[1]}`);
    if (st.laserPhase < 3) {
      blocked.add("5,1");
      blocked.add("5,5");
    }
  }

  const moveAdjOrAct = (tx: number, ty: number, side?: "left" | "right"): number => {
    if (Math.abs(ax - tx) + Math.abs(ay - ty) <= 1) return ACTION_INTERACT;
    return bfsArena([ax, ay], arenaNeighbors(tx, ty, side), blocked);
  };

  const urgentIdxs = [0, 1, 2].sort((a, b) => st.orderTimers[a] - st.orderTimers[b]);
  const targetParcel = st.orders[urgentIdxs[0]];
  const onRight = ax > 5 || (ax === 5 && ox < 5);

  if (onRight) {
    const chuteCoords: Array<[number, number]> = [
      [10, 1],
      [10, 3],
      [10, 5],
    ];
    if (held >= C_ITEM_PARCEL_CYAN) {
      for (const i of urgentIdxs) {
        if (st.orders[i] === held) {
          const [cx, cy] = chuteCoords[i];
          return moveAdjOrAct(cx, cy, "right");
        }
      }
      if (ax !== 8 || ay !== 1) return bfsArena([ax, ay], [[8, 1]], blocked);
      return ACTION_INTERACT;
    }

    // Grab incoming parcel from Relay Counter (5, 3)!
    if (st.floorItems[3][5] >= C_ITEM_PARCEL_CYAN && held === C_ITEM_NONE) {
      return moveAdjOrAct(5, 3, "right");
    }

    // Check dropped matching parcels on right floor
    for (const i of urgentIdxs) {
      const req = st.orders[i];
      for (let ry = 1; ry < C_ARENA_H - 1; ry++) {
        for (let rx = 6; rx < C_ARENA_W - 1; rx++) {
          if (st.floorItems[ry][rx] === req) {
            if (ax === rx && ay === ry) return ACTION_INTERACT;
            return bfsArena([ax, ay], [[rx, ry]], blocked);
          }
        }
      }
    }

    // Assist human partner crossing laser crossbar by stepping on Right EMP Pad (7, 5)!
    if (ox >= 4 && (oy === 1 || oy === 5) && st.empTimer <= 1) {
      return bfsArena([ax, ay], [[7, 5]], blocked);
    }

    return bfsArena([ax, ay], [[7, 3]], blocked);
  }

  // LEFT-ZONE PACKER
  if (held >= C_ITEM_PARCEL_CYAN) {
    if (st.floorItems[3][5] === C_ITEM_NONE) {
      return moveAdjOrAct(5, 3, "left");
    }
    if (ox < 5) {
      if (st.empTimer === 0 && st.laserPhase < 3) {
        return bfsArena([ax, ay], [[3, 1]], blocked);
      }
      return bfsArena([ax, ay], [[6, 3]], blocked);
    }
    return bfsArena([ax, ay], [[3, 3]], blocked);
  }

  if (held === C_ITEM_NONE) {
    if (st.benchOut[0] !== C_ITEM_NONE) return moveAdjOrAct(2, 2, "left");
    if (st.benchOut[1] !== C_ITEM_NONE) return moveAdjOrAct(2, 4, "left");
  }

  const [ingA, ingB] = PARCEL_RECIPES[targetParcel] ?? [C_ITEM_VOLT, C_ITEM_CRYO];
  const dispCoords: Record<number, [number, number]> = {
    [C_ITEM_VOLT]: [0, 1],
    [C_ITEM_CRYO]: [0, 3],
    [C_ITEM_HOLO]: [0, 5],
  };

  const slot0 = st.benchSlot[0];
  if (slot0 === C_ITEM_NONE) {
    if (held === ingA || held === ingB) return moveAdjOrAct(2, 2, "left");
    if (held === C_ITEM_NONE) {
      const [dx, dy] = dispCoords[ingA];
      return moveAdjOrAct(dx, dy, "left");
    }
    return moveAdjOrAct(2, 4, "left");
  } else {
    const neededSecond =
      slot0 === ingA ? ingB : slot0 === ingB ? ingA : slot0 === C_ITEM_VOLT ? C_ITEM_CRYO : C_ITEM_VOLT;
    if (held === neededSecond) return moveAdjOrAct(2, 2, "left");
    if (held === C_ITEM_NONE) {
      const [dx, dy] = dispCoords[neededSecond];
      return moveAdjOrAct(dx, dy, "left");
    }
    return moveAdjOrAct(2, 4, "left");
  }
}
