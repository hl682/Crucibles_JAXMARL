/**
 * Pure TypeScript client-side simulation mirror for Fog Tactics (fog_tactics_v2).
 * 14x10 grid with base depots, mineral harvesting nodes, broadcast Euclidean Fog-of-War masking,
 * ability cooldown registers (Dash, Shield, Attack), and tactical micro-control heuristic AI.
 */

import { SimEvent } from "./blastArena";

export const FOG_W = 14;
export const FOG_H = 10;
export const FOG_MAX_STEPS = 300;

export const R_VIS = 4.0;
export const R_VIS_SQ = 16.0;
export const R_BASE_VIS = 3.0;
export const R_BASE_VIS_SQ = 9.0;
export const R_ATTACK = 3.0;
export const R_ATTACK_SQ = 9.0;

// Action IDs
export const ACTION_NOOP = 0;
export const ACTION_UP = 1;
export const ACTION_DOWN = 2;
export const ACTION_LEFT = 3;
export const ACTION_RIGHT = 4;
export const ACTION_HARVEST = 5;
export const ACTION_ATTACK = 6;
export const ACTION_DASH = 7;
export const ACTION_SHIELD = 8;

export const ACTION_DELTAS: ReadonlyArray<[number, number]> = [
  [0, 0],
  [0, -1],
  [0, 1],
  [-1, 0],
  [1, 0],
  [0, 0],
  [0, 0],
  [0, 0],
  [0, 0],
];

export const MAX_CARGO = 3;
export const MAX_HP = 100;
export const MAX_SHIELD = 50;
export const SHIELD_BOOST = 25;
export const ATTACK_DAMAGE = 20;

export const CD_DASH = 3;
export const CD_SHIELD = 5;
export const CD_ATTACK = 2;

export interface MineralNode {
  pos: [number, number];
  capacity: number;
  active: boolean;
}

export interface FogUnit {
  pos: [number, number];
  prevPos: [number, number];
  facing: number; // 1: UP, 2: DOWN, 3: LEFT, 4: RIGHT
  hp: number;
  shield: number;
  cargo: number;
  dashCd: number;
  shieldCd: number;
  attackCd: number;
  alive: boolean;
  score: number;
}

export interface FogBeam {
  from: [number, number];
  to: [number, number];
  team: number;
}

export interface FogSimState {
  stepCount: number;
  solid: boolean[][]; // [FOG_H][FOG_W]
  bases: [[number, number], [number, number]]; // Team 0 base, Team 1 base
  bankedResources: [number, number];
  nodes: MineralNode[];
  units: [FogUnit, FogUnit];
  visMasks: [boolean[][], boolean[][]]; // Team 0 fog, Team 1 fog
  activeBeams: FogBeam[];
  deliveries: number;
  done: boolean;
}

export function buildFogObstacles(): boolean[][] {
  const solid: boolean[][] = Array.from({ length: FOG_H }, () =>
    Array(FOG_W).fill(false),
  );
  // Outer boundaries
  for (let c = 0; c < FOG_W; c++) {
    solid[0][c] = true;
    solid[FOG_H - 1][c] = true;
  }
  for (let r = 0; r < FOG_H; r++) {
    solid[r][0] = true;
    solid[r][FOG_W - 1] = true;
  }

  // Symmetric tactical obstacles / cover formations
  solid[3][3] = true;
  solid[3][4] = true;
  solid[4][3] = true;

  solid[6][10] = true;
  solid[6][9] = true;
  solid[5][10] = true;

  // Central choke covers
  solid[4][7] = true;
  solid[5][6] = true;

  return solid;
}

export const FOG_SOLID = buildFogObstacles();

export function computeTeamVision(
  units: FogUnit[],
  teamIdx: number,
  basePos: [number, number],
): boolean[][] {
  const mask: boolean[][] = Array.from({ length: FOG_H }, () =>
    Array(FOG_W).fill(false),
  );

  // Base depot static vision
  const [bx, by] = basePos;
  for (let r = 0; r < FOG_H; r++) {
    for (let c = 0; c < FOG_W; c++) {
      const d2 = (c - bx) * (c - bx) + (r - by) * (r - by);
      if (d2 <= R_BASE_VIS_SQ) {
        mask[r][c] = true;
      }
    }
  }

  // Active unit vision
  const unit = units[teamIdx];
  if (unit.alive) {
    const [ux, uy] = unit.pos;
    for (let r = 0; r < FOG_H; r++) {
      for (let c = 0; c < FOG_W; c++) {
        const d2 = (c - ux) * (c - ux) + (r - uy) * (r - uy);
        if (d2 <= R_VIS_SQ) {
          mask[r][c] = true;
        }
      }
    }
  }

  return mask;
}

export function createFogState(): FogSimState {
  const bases: [[number, number], [number, number]] = [
    [1, 1],
    [FOG_W - 2, FOG_H - 2],
  ];

  const nodes: MineralNode[] = [
    { pos: [2, 5], capacity: 10, active: true },
    { pos: [6, 2], capacity: 10, active: true },
    { pos: [7, 7], capacity: 10, active: true },
    { pos: [11, 4], capacity: 10, active: true },
  ];

  const u0: FogUnit = {
    pos: [2, 2],
    prevPos: [2, 2],
    facing: ACTION_RIGHT,
    hp: MAX_HP,
    shield: 0,
    cargo: 0,
    dashCd: 0,
    shieldCd: 0,
    attackCd: 0,
    alive: true,
    score: 0,
  };

  const u1: FogUnit = {
    pos: [FOG_W - 3, FOG_H - 3],
    prevPos: [FOG_W - 3, FOG_H - 3],
    facing: ACTION_LEFT,
    hp: MAX_HP,
    shield: 0,
    cargo: 0,
    dashCd: 0,
    shieldCd: 0,
    attackCd: 0,
    alive: true,
    score: 0,
  };

  const units: [FogUnit, FogUnit] = [u0, u1];
  const vis0 = computeTeamVision(units, 0, bases[0]);
  const vis1 = computeTeamVision(units, 1, bases[1]);

  return {
    stepCount: 0,
    solid: FOG_SOLID,
    bases,
    bankedResources: [0, 0],
    nodes,
    units,
    visMasks: [vis0, vis1],
    activeBeams: [],
    deliveries: 0,
    done: false,
  };
}

export function stepFog(
  state: FogSimState,
  a0: number,
  a1: number,
  concurrentSkills?: [number, number],
): { state: FogSimState; events: SimEvent[] } {
  const events: SimEvent[] = [];
  const rawActions = [a0, a1];
  const activeBeams: FogBeam[] = [];

  const units: [FogUnit, FogUnit] = [
    {
      ...state.units[0],
      pos: [state.units[0].pos[0], state.units[0].pos[1]],
      prevPos: [state.units[0].pos[0], state.units[0].pos[1]],
    },
    {
      ...state.units[1],
      pos: [state.units[1].pos[0], state.units[1].pos[1]],
      prevPos: [state.units[1].pos[0], state.units[1].pos[1]],
    },
  ];

  const nodes = state.nodes.map((n) => ({
    ...n,
    pos: [n.pos[0], n.pos[1]] as [number, number],
  }));
  const bankedResources: [number, number] = [...state.bankedResources];

  // Resolve Contextual Arcade Interaction:
  // If player inputs ACTION_HARVEST (5 from Space/E), adapt smartly:
  // - Adjacent to depot and has cargo -> deposit
  // - Adjacent to mineral node and has capacity -> harvest
  // - In combat range of enemy and attackCd == 0 -> attack
  // - Otherwise if shieldCd == 0 and hp < 80 -> shield
  const moveActions = [0, 0];
  const skillActions = [0, 0];

  for (let i = 0; i < 2; i++) {
    const act = rawActions[i];
    const extSkill = concurrentSkills?.[i] ?? 0;
    const u = units[i];
    const opp = units[1 - i];
    if (!u.alive) continue;

    if (act >= ACTION_UP && act <= ACTION_RIGHT) {
      moveActions[i] = act;
    }

    const candSkill = extSkill >= ACTION_HARVEST ? extSkill : act >= ACTION_HARVEST ? act : 0;
    if (candSkill === ACTION_HARVEST) {
      const [bx, by] = state.bases[i];
      const adjBase = Math.abs(u.pos[0] - bx) + Math.abs(u.pos[1] - by) <= 1;
      if (adjBase && u.cargo > 0) {
        skillActions[i] = ACTION_HARVEST;
      } else {
        const adjNode = nodes.find(
          (n) => n.active && n.capacity > 0 && Math.abs(u.pos[0] - n.pos[0]) + Math.abs(u.pos[1] - n.pos[1]) <= 1,
        );
        if (adjNode && u.cargo < MAX_CARGO) {
          skillActions[i] = ACTION_HARVEST;
        } else {
          const d2 = (opp.pos[0] - u.pos[0]) ** 2 + (opp.pos[1] - u.pos[1]) ** 2;
          if (opp.alive && d2 <= R_ATTACK_SQ && u.attackCd === 0) {
            skillActions[i] = ACTION_ATTACK;
          } else {
            skillActions[i] = ACTION_HARVEST;
          }
        }
      }
    } else {
      skillActions[i] = candSkill;
    }
  }

  // 1. Decrement cooldowns
  for (let i = 0; i < 2; i++) {
    const u = units[i];
    if (u.dashCd > 0) u.dashCd--;
    if (u.shieldCd > 0) u.shieldCd--;
    if (u.attackCd > 0) u.attackCd--;
  }

  // 2. Update facing from moveActions first so Dash goes in intended direction!
  for (let i = 0; i < 2; i++) {
    if (units[i].alive && moveActions[i] >= ACTION_UP && moveActions[i] <= ACTION_RIGHT) {
      units[i].facing = moveActions[i];
    }
  }

  // 3. Ability Triggers (Shield, Attack, Dash)
  const dashed = [false, false];
  for (let i = 0; i < 2; i++) {
    const u = units[i];
    const opp = units[1 - i];
    const act = skillActions[i];
    if (!u.alive) continue;

    if (act === ACTION_SHIELD && u.shieldCd === 0) {
      u.shield = Math.min(MAX_SHIELD, u.shield + SHIELD_BOOST);
      u.shieldCd = CD_SHIELD;
      events.push({ kind: "shield", x: u.pos[0], y: u.pos[1], agentIdx: i });
    } else if (act === ACTION_ATTACK && u.attackCd === 0) {
      const d2 = (opp.pos[0] - u.pos[0]) ** 2 + (opp.pos[1] - u.pos[1]) ** 2;
      if (opp.alive && d2 <= R_ATTACK_SQ) {
        u.attackCd = CD_ATTACK;
        activeBeams.push({
          from: [u.pos[0], u.pos[1]],
          to: [opp.pos[0], opp.pos[1]],
          team: i,
        });
        events.push({ kind: "attack", x: opp.pos[0], y: opp.pos[1], agentIdx: i });

        let dmg = ATTACK_DAMAGE;
        if (opp.shield > 0) {
          const absorbed = Math.min(opp.shield, dmg);
          opp.shield -= absorbed;
          dmg -= absorbed;
        }
        if (dmg > 0) {
          opp.hp = Math.max(0, opp.hp - dmg);
          if (opp.hp === 0) {
            opp.alive = false;
            u.score += 50;
          }
        }
        u.score += 15;
      }
    } else if (act === ACTION_DASH && u.dashCd === 0) {
      const [dx, dy] = ACTION_DELTAS[u.facing];
      // Try 2-tile dash first, fallback to 1-tile dash if 2-tile is wall
      for (const dist of [2, 1]) {
        const targetX = u.pos[0] + dx * dist;
        const targetY = u.pos[1] + dy * dist;
        if (
          targetX >= 0 &&
          targetX < FOG_W &&
          targetY >= 0 &&
          targetY < FOG_H &&
          !FOG_SOLID[targetY][targetX] &&
          !(opp.alive && opp.pos[0] === targetX && opp.pos[1] === targetY)
        ) {
          u.dashCd = CD_DASH;
          u.pos[0] = targetX;
          u.pos[1] = targetY;
          dashed[i] = true;
          events.push({ kind: "dash", x: u.pos[0], y: u.pos[1], agentIdx: i });
          break;
        }
      }
    }
  }

  // 4. Cardinal Movement (if didn't Dash this tick)
  const candPos: [[number, number], [number, number]] = [
    [units[0].pos[0], units[0].pos[1]],
    [units[1].pos[0], units[1].pos[1]],
  ];

  for (let i = 0; i < 2; i++) {
    const u = units[i];
    const act = moveActions[i];
    if (!u.alive || dashed[i]) continue;

    if (act >= ACTION_UP && act <= ACTION_RIGHT) {
      u.facing = act;
      const [dx, dy] = ACTION_DELTAS[act];
      const nx = u.pos[0] + dx;
      const ny = u.pos[1] + dy;
      if (nx >= 0 && nx < FOG_W && ny >= 0 && ny < FOG_H && !FOG_SOLID[ny][nx]) {
        candPos[i] = [nx, ny];
      }
    }
  }

  // Conflict check: units cannot occupy same tile
  if (
    units[0].alive &&
    units[1].alive &&
    candPos[0][0] === candPos[1][0] &&
    candPos[0][1] === candPos[1][1]
  ) {
    candPos[0] = [units[0].pos[0], units[0].pos[1]];
    candPos[1] = [units[1].pos[0], units[1].pos[1]];
  }

  units[0].pos = candPos[0];
  units[1].pos = candPos[1];

  // 4. Harvesting & Automatic Base Depot Banking
  let totalDeliveries = state.deliveries;
  for (let i = 0; i < 2; i++) {
    const u = units[i];
    const act = skillActions[i];
    if (!u.alive) continue;

    // Auto-deposit whenever returning adjacent to friendly base depot with cargo!
    const [bx, by] = state.bases[i];
    if (Math.abs(u.pos[0] - bx) + Math.abs(u.pos[1] - by) <= 1 && u.cargo > 0) {
      bankedResources[i] += u.cargo;
      totalDeliveries += u.cargo;
      u.score += u.cargo * 25;
      events.push({
        kind: "deposit",
        x: bx,
        y: by,
        value: u.cargo,
        agentIdx: i,
      });
      u.cargo = 0;
      continue;
    }

    if (act === ACTION_HARVEST && u.cargo < MAX_CARGO) {
      for (const node of nodes) {
        if (
          node.active &&
          node.capacity > 0 &&
          Math.abs(u.pos[0] - node.pos[0]) + Math.abs(u.pos[1] - node.pos[1]) <= 1
        ) {
          node.capacity--;
          u.cargo++;
          u.score += 5;
          if (node.capacity <= 0) node.active = false;
          events.push({
            kind: "harvest",
            x: node.pos[0],
            y: node.pos[1],
            value: 1,
            agentIdx: i,
          });
          break;
        }
      }
    }
  }

  // 5. Update team visibility masks
  const vis0 = computeTeamVision(units, 0, state.bases[0]);
  const vis1 = computeTeamVision(units, 1, state.bases[1]);

  const allNodesEmpty = nodes.every((n) => !n.active || n.capacity <= 0);
  const noCargoLeft = units[0].cargo === 0 && units[1].cargo === 0;
  const done =
    state.stepCount + 1 >= FOG_MAX_STEPS ||
    !units[0].alive ||
    !units[1].alive ||
    (allNodesEmpty && noCargoLeft);

  return {
    state: {
      stepCount: state.stepCount + 1,
      solid: state.solid,
      bases: state.bases,
      bankedResources,
      nodes,
      units,
      visMasks: [vis0, vis1],
      activeBeams,
      deliveries: totalDeliveries,
      done,
    },
    events,
  };
}

/**
 * Tactical Micro HFSM Partner AI for Fog Tactics:
 * - When in danger / wounded -> Shield / Retreat
 * - When enemy in range -> Attack / Kite
 * - When cargo full -> Navigate to base depot & deposit
 * - When cargo has room -> Navigate to closest mineral node & harvest
 */
export function chooseFogPartnerAction(state: FogSimState, agentIdx: number): number {
  const me = state.units[agentIdx];
  const opp = state.units[1 - agentIdx];
  if (!me.alive) return ACTION_NOOP;

  const [myPos0, myPos1] = me.pos;
  const oppPos = opp.pos;
  const oppAlive = opp.alive;

  // 1. Combat & Defense
  const d2ToOpp = (oppPos[0] - myPos0) ** 2 + (oppPos[1] - myPos1) ** 2;
  const oppVisible = state.visMasks[agentIdx][oppPos[1]][oppPos[0]];

  if (oppAlive && oppVisible && d2ToOpp <= R_ATTACK_SQ) {
    if (me.hp < 60 && me.shieldCd === 0) return ACTION_SHIELD;
    if (me.attackCd === 0) return ACTION_ATTACK;
  }

  // 2. Deposit Cargo at Base Depot
  const [bx, by] = state.bases[agentIdx];
  const activeNodes = state.nodes.filter((n) => n.active && n.capacity > 0);
  const needDeposit = me.cargo >= MAX_CARGO || (activeNodes.length === 0 && me.cargo > 0);

  if (needDeposit) {
    if (Math.abs(myPos0 - bx) + Math.abs(myPos1 - by) <= 1) {
      return ACTION_HARVEST; // Deposit
    }
    const baseGoals = getWalkableNeighbors(bx, by);
    const act = bfsPathfind([myPos0, myPos1], baseGoals);
    if (act !== ACTION_NOOP) return act;
  }

  // 3. Harvest Mineral Nodes
  if (activeNodes.length > 0) {
    activeNodes.sort((a, b) => {
      const da = Math.abs(myPos0 - a.pos[0]) + Math.abs(myPos1 - a.pos[1]);
      const db = Math.abs(myPos0 - b.pos[0]) + Math.abs(myPos1 - b.pos[1]);
      return da - db;
    });
    const targetNode = activeNodes[0];
    if (
      Math.abs(myPos0 - targetNode.pos[0]) + Math.abs(myPos1 - targetNode.pos[1]) <=
      1
    ) {
      return ACTION_HARVEST;
    }
    const nodeGoals = getWalkableNeighbors(targetNode.pos[0], targetNode.pos[1]);
    const act = bfsPathfind([myPos0, myPos1], nodeGoals);
    if (act !== ACTION_NOOP) return act;
  }

  // 4. Hunt Enemy if minerals depleted
  if (oppAlive) {
    const act = bfsPathfind([myPos0, myPos1], getWalkableNeighbors(oppPos[0], oppPos[1]));
    if (act !== ACTION_NOOP) return act;
  }

  return ACTION_NOOP;
}

function getWalkableNeighbors(x: number, y: number): Array<[number, number]> {
  const nbrs: Array<[number, number]> = [];
  const dirs = [
    [0, -1],
    [0, 1],
    [-1, 0],
    [1, 0],
  ];
  for (const [dx, dy] of dirs) {
    const nx = x + dx;
    const ny = y + dy;
    if (nx >= 0 && nx < FOG_W && ny >= 0 && ny < FOG_H && !FOG_SOLID[ny][nx]) {
      nbrs.push([nx, ny]);
    }
  }
  return nbrs;
}

function bfsPathfind(
  start: [number, number],
  goals: Array<[number, number]>,
): number {
  const goalSet = new Set(goals.map(([gx, gy]) => `${gx},${gy}`));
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
    if (nx >= 0 && nx < FOG_W && ny >= 0 && ny < FOG_H && !FOG_SOLID[ny][nx]) {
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
      if (
        nx >= 0 &&
        nx < FOG_W &&
        ny >= 0 &&
        ny < FOG_H &&
        !FOG_SOLID[ny][nx] &&
        !visited.has(key)
      ) {
        if (goalSet.has(`${nx},${ny}`)) return firstAct;
        visited.add(key);
        queue.push([nx, ny, firstAct]);
      }
    }
  }

  return ACTION_NOOP;
}
