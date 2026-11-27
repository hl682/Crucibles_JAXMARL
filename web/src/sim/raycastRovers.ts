/**
 * Pure TypeScript client-side simulation mirror for Raycast Rovers (raycast_rovers_v2).
 * Continuous 2D kinematics with linear/angular aerodynamic drag, 16-beam raycast LiDAR,
 * circular obstacle pillars, laser dogfight mechanics, and APF heuristic partner AI.
 */

import { SimEvent } from "./blastArena";

export const ARENA_W = 16.0;
export const ARENA_H = 16.0;
export const ROVERS_MAX_STEPS = 1500; // 60s at 25Hz real-time physics!

export const ROVER_RADIUS = 0.5;
export const ROVER_MASS = 1.0;
export const ROVER_INERTIA = 0.5;
export const LINEAR_DRAG = 0.65;
export const ANGULAR_DRAG = 2.2;
export const DT = 0.04;
export const RESTITUTION = 0.5;

export const F_THRUST_MAX = 9.5;
export const TAU_STEER_MAX = 6.5;
export const NUM_LIDAR_RAYS = 16;
export const LIDAR_MAX_DIST = 20.0;
export const LASER_RANGE = 12.5;
export const LASER_COOLDOWN_TICKS = 14;
export const MAX_HEALTH = 10;

export interface RoverMultiControl {
  thrust: number; // [-1, 1]
  steer: number;  // [-1, 1]
  fire: boolean;
}

export type RoverActionInput = number | RoverMultiControl;

// Actions matching JaxMARL Discrete(6)
export const ACTION_NOOP = 0;
export const ACTION_FORWARD = 1;
export const ACTION_REVERSE = 2;
export const ACTION_TURN_LEFT = 3;
export const ACTION_TURN_RIGHT = 4;
export const ACTION_LASER = 5;

// Circular pillars in arena
export const PILLAR_CENTERS: ReadonlyArray<[number, number]> = [
  [4.0, 4.0],
  [12.0, 4.0],
  [4.0, 12.0],
  [12.0, 12.0],
  [8.0, 8.0],
];
export const PILLAR_RADII: ReadonlyArray<number> = [1.0, 1.0, 1.0, 1.0, 1.4];

export interface RoverEntity {
  pos: [number, number];
  vel: [number, number];
  theta: number; // heading in radians [-pi, pi)
  omega: number; // angular velocity
  cooldown: number;
  health: number;
  score: number;
  hits: number;
  lidarDists: number[]; // 16 normalized distances [0, 1]
  laserFired: boolean;
  laserHit: boolean;
}

export interface RoversSimState {
  stepCount: number;
  rovers: [RoverEntity, RoverEntity];
  prevRovers: [RoverEntity, RoverEntity];
  done: boolean;
}

export function createRoversState(): RoversSimState {
  const r0: RoverEntity = {
    pos: [3.0, 8.0],
    vel: [0.0, 0.0],
    theta: 0.0,
    omega: 0.0,
    cooldown: 0,
    health: MAX_HEALTH,
    score: 0,
    hits: 0,
    lidarDists: Array(NUM_LIDAR_RAYS).fill(1.0),
    laserFired: false,
    laserHit: false,
  };
  const r1: RoverEntity = {
    pos: [13.0, 8.0],
    vel: [0.0, 0.0],
    theta: Math.PI,
    omega: 0.0,
    cooldown: 0,
    health: MAX_HEALTH,
    score: 0,
    hits: 0,
    lidarDists: Array(NUM_LIDAR_RAYS).fill(1.0),
    laserFired: false,
    laserHit: false,
  };

  computeLidarForRover(r0, r1.pos);
  computeLidarForRover(r1, r0.pos);

  return {
    stepCount: 0,
    rovers: [r0, r1],
    prevRovers: [{ ...r0 }, { ...r1 }],
    done: false,
  };
}

export function computeLidarForRover(rover: RoverEntity, oppPos: [number, number]): void {
  const dists: number[] = [];
  const [ox, oy] = rover.pos;

  for (let k = 0; k < NUM_LIDAR_RAYS; k++) {
    const angle = rover.theta + (2.0 * Math.PI * k) / NUM_LIDAR_RAYS;
    const dx = Math.cos(angle);
    const dy = Math.sin(angle);

    let minD = LIDAR_MAX_DIST;

    // 1. Ray-Segment intersection against 4 arena walls:
    // x = 0, x = ARENA_W, y = 0, y = ARENA_H
    if (dx < -1e-5) {
      const t = (0 - ox) / dx;
      if (t > 0 && t < minD) minD = t;
    } else if (dx > 1e-5) {
      const t = (ARENA_W - ox) / dx;
      if (t > 0 && t < minD) minD = t;
    }
    if (dy < -1e-5) {
      const t = (0 - oy) / dy;
      if (t > 0 && t < minD) minD = t;
    } else if (dy > 1e-5) {
      const t = (ARENA_H - oy) / dy;
      if (t > 0 && t < minD) minD = t;
    }

    // 2. Ray-Circle intersection against 5 circular pillars
    for (let p = 0; p < PILLAR_CENTERS.length; p++) {
      const [cx, cy] = PILLAR_CENTERS[p];
      const r = PILLAR_RADII[p];
      const mx = ox - cx;
      const my = oy - cy;
      const b = mx * dx + my * dy;
      const c = mx * mx + my * my - r * r;
      const disc = b * b - c;
      if (disc >= 0) {
        const t = -b - Math.sqrt(disc);
        if (t > 0 && t < minD) {
          minD = t;
        }
      }
    }

    // 3. Ray-Circle intersection against opponent hull
    {
      const mx = ox - oppPos[0];
      const my = oy - oppPos[1];
      const b = mx * dx + my * dy;
      const c = mx * mx + my * my - ROVER_RADIUS * ROVER_RADIUS;
      const disc = b * b - c;
      if (disc >= 0) {
        const t = -b - Math.sqrt(disc);
        if (t > 0 && t < minD) {
          minD = t;
        }
      }
    }

    dists.push(Math.min(1.0, minD / LIDAR_MAX_DIST));
  }

  rover.lidarDists = dists;
}

export function lineIntersectsPillars(
  p1: [number, number],
  p2: [number, number],
): boolean {
  const d = [p2[0] - p1[0], p2[1] - p1[1]];
  const dLenSq = d[0] * d[0] + d[1] * d[1];
  if (dLenSq < 1e-6) return false;
  const dLen = Math.sqrt(dLenSq);
  const du = [d[0] / dLen, d[1] / dLen];

  for (let i = 0; i < PILLAR_CENTERS.length; i++) {
    const [cx, cy] = PILLAR_CENTERS[i];
    const r = PILLAR_RADII[i];
    const mx = p1[0] - cx;
    const my = p1[1] - cy;
    const b = mx * du[0] + my * du[1];
    const c = mx * mx + my * my - r * r;
    const disc = b * b - c;
    if (disc >= 0) {
      const t = -b - Math.sqrt(disc);
      if (t > 0 && t < dLen) {
        return true;
      }
    }
  }
  return false;
}

export function steerTowardAngle(theta: number, omega: number, targetAngle: number): number {
  let diff = targetAngle - theta;
  while (diff > Math.PI) diff -= 2 * Math.PI;
  while (diff < -Math.PI) diff += 2 * Math.PI;
  const raw = diff * 3.6 - omega * 0.28;
  return Math.max(-1.0, Math.min(1.0, raw));
}

export function stepRovers(
  state: RoversSimState,
  a0: RoverActionInput,
  a1: RoverActionInput,
): { state: RoversSimState; events: SimEvent[] } {
  const events: SimEvent[] = [];
  const actions: [RoverActionInput, RoverActionInput] = [a0, a1];

  const nextRovers: [RoverEntity, RoverEntity] = [
    {
      ...state.rovers[0],
      pos: [state.rovers[0].pos[0], state.rovers[0].pos[1]],
      vel: [state.rovers[0].vel[0], state.rovers[0].vel[1]],
      lidarDists: [...state.rovers[0].lidarDists],
      laserFired: false,
      laserHit: false,
    },
    {
      ...state.rovers[1],
      pos: [state.rovers[1].pos[0], state.rovers[1].pos[1]],
      vel: [state.rovers[1].vel[0], state.rovers[1].vel[1]],
      lidarDists: [...state.rovers[1].lidarDists],
      laserFired: false,
      laserHit: false,
    },
  ];

  // 1. Actuation translation & rotation
  for (let i = 0; i < 2; i++) {
    const rover = nextRovers[i];
    const act = actions[i];

    let uThrust = 0.0;
    let uSteer = 0.0;
    let wantsFire = false;

    if (typeof act === "number") {
      if (act === ACTION_FORWARD) uThrust = 1.0;
      else if (act === ACTION_REVERSE) uThrust = -0.55;
      else if (act === ACTION_TURN_LEFT) uSteer = -1.0;
      else if (act === ACTION_TURN_RIGHT) uSteer = 1.0;
      else if (act === ACTION_LASER) {
        uThrust = 0.45;
        wantsFire = true;
      }
    } else {
      uThrust = Math.max(-1.0, Math.min(1.0, act.thrust));
      uSteer = Math.max(-1.0, Math.min(1.0, act.steer));
      wantsFire = act.fire;
    }

    if (rover.cooldown > 0) rover.cooldown--;

    // Laser weapon discharge
    if (wantsFire && rover.cooldown <= 0) {
      rover.laserFired = true;
      rover.cooldown = LASER_COOLDOWN_TICKS;
      events.push({ kind: "laser_fire", x: rover.pos[0], y: rover.pos[1], agentIdx: i });

      const opp = nextRovers[1 - i];
      const relOpp = [opp.pos[0] - rover.pos[0], opp.pos[1] - rover.pos[1]];
      const distOpp = Math.sqrt(relOpp[0] * relOpp[0] + relOpp[1] * relOpp[1]);
      const oppAngle = Math.atan2(relOpp[1], relOpp[0]);
      let angleDiff = oppAngle - rover.theta;
      while (angleDiff > Math.PI) angleDiff -= 2 * Math.PI;
      while (angleDiff < -Math.PI) angleDiff += 2 * Math.PI;

      if (distOpp <= LASER_RANGE && Math.abs(angleDiff) < 0.25) {
        if (!lineIntersectsPillars(rover.pos, opp.pos)) {
          rover.laserHit = true;
          rover.hits++;
          rover.score += 25;
          opp.health = Math.max(0, opp.health - 2);
          events.push({
            kind: "laser_hit",
            x: opp.pos[0],
            y: opp.pos[1],
            value: 2,
            agentIdx: 1 - i,
          });
        }
      }
    }

    // Kinematics numerical integration
    const fx = uThrust * F_THRUST_MAX * Math.cos(rover.theta);
    const fy = uThrust * F_THRUST_MAX * Math.sin(rover.theta);
    const tau = uSteer * TAU_STEER_MAX;

    rover.vel[0] += (fx / ROVER_MASS - LINEAR_DRAG * rover.vel[0]) * DT;
    rover.vel[1] += (fy / ROVER_MASS - LINEAR_DRAG * rover.vel[1]) * DT;
    rover.pos[0] += rover.vel[0] * DT;
    rover.pos[1] += rover.vel[1] * DT;

    rover.omega += (tau / ROVER_INERTIA - ANGULAR_DRAG * rover.omega) * DT;
    rover.theta += rover.omega * DT;
    while (rover.theta > Math.PI) rover.theta -= 2 * Math.PI;
    while (rover.theta < -Math.PI) rover.theta += 2 * Math.PI;

    // Arena boundary restitution
    if (rover.pos[0] < ROVER_RADIUS) {
      rover.pos[0] = ROVER_RADIUS;
      rover.vel[0] = -rover.vel[0] * RESTITUTION;
    } else if (rover.pos[0] > ARENA_W - ROVER_RADIUS) {
      rover.pos[0] = ARENA_W - ROVER_RADIUS;
      rover.vel[0] = -rover.vel[0] * RESTITUTION;
    }
    if (rover.pos[1] < ROVER_RADIUS) {
      rover.pos[1] = ROVER_RADIUS;
      rover.vel[1] = -rover.vel[1] * RESTITUTION;
    } else if (rover.pos[1] > ARENA_H - ROVER_RADIUS) {
      rover.pos[1] = ARENA_H - ROVER_RADIUS;
      rover.vel[1] = -rover.vel[1] * RESTITUTION;
    }

    // Pillar collision restitution
    for (let p = 0; p < PILLAR_CENTERS.length; p++) {
      const [cx, cy] = PILLAR_CENTERS[p];
      const r = PILLAR_RADII[p];
      const dx = rover.pos[0] - cx;
      const dy = rover.pos[1] - cy;
      const d = Math.sqrt(dx * dx + dy * dy);
      const minD = r + ROVER_RADIUS;
      if (d < minD && d > 1e-4) {
        const nx = dx / d;
        const ny = dy / d;
        rover.pos[0] = cx + nx * minD;
        rover.pos[1] = cy + ny * minD;
        const vn = rover.vel[0] * nx + rover.vel[1] * ny;
        if (vn < 0) {
          rover.vel[0] -= (1 + RESTITUTION) * vn * nx;
          rover.vel[1] -= (1 + RESTITUTION) * vn * ny;
        }
      }
    }
  }

  // Inter-rover collision resolution
  const r0 = nextRovers[0];
  const r1 = nextRovers[1];
  const dx = r1.pos[0] - r0.pos[0];
  const dy = r1.pos[1] - r0.pos[1];
  const dist = Math.sqrt(dx * dx + dy * dy);
  const minOverlap = ROVER_RADIUS * 2;
  if (dist < minOverlap && dist > 1e-4) {
    const nx = dx / dist;
    const ny = dy / dist;
    const overlap = minOverlap - dist;
    r0.pos[0] -= nx * overlap * 0.5;
    r0.pos[1] -= ny * overlap * 0.5;
    r1.pos[0] += nx * overlap * 0.5;
    r1.pos[1] += ny * overlap * 0.5;

    const rvx = r1.vel[0] - r0.vel[0];
    const rvy = r1.vel[1] - r0.vel[1];
    const vn = rvx * nx + rvy * ny;
    if (vn < 0) {
      const impulse = (-(1 + RESTITUTION) * vn) / 2.0;
      r0.vel[0] -= nx * impulse;
      r0.vel[1] -= ny * impulse;
      r1.vel[0] += nx * impulse;
      r1.vel[1] += ny * impulse;
    }
  }

  // Recompute LiDAR scans
  computeLidarForRover(nextRovers[0], nextRovers[1].pos);
  computeLidarForRover(nextRovers[1], nextRovers[0].pos);

  const done =
    nextRovers[0].health <= 0 ||
    nextRovers[1].health <= 0 ||
    state.stepCount + 1 >= ROVERS_MAX_STEPS;

  return {
    state: {
      stepCount: state.stepCount + 1,
      rovers: nextRovers,
      prevRovers: [
        { ...state.rovers[0], pos: [...state.rovers[0].pos] },
        { ...state.rovers[1], pos: [...state.rovers[1].pos] },
      ],
      done,
    },
    events,
  };
}

/**
 * Artificial Potential Field (APF) Heuristic Bot for Raycast Rovers:
 * - Balances attractive force to enemy with repulsive forces from walls and pillars
 * - Locks on and discharges laser weapon when line of sight is clear
 */
export function chooseRoversPartnerAction(
  state: RoversSimState,
  agentIdx: number,
): RoverMultiControl {
  const me = state.rovers[agentIdx];
  const opp = state.rovers[1 - agentIdx];

  const relOpp = [opp.pos[0] - me.pos[0], opp.pos[1] - me.pos[1]];
  const distOpp = Math.sqrt(relOpp[0] * relOpp[0] + relOpp[1] * relOpp[1]);
  const oppAngle = Math.atan2(relOpp[1], relOpp[0]);
  let angleDiff = oppAngle - me.theta;
  while (angleDiff > Math.PI) angleDiff -= 2 * Math.PI;
  while (angleDiff < -Math.PI) angleDiff += 2 * Math.PI;

  const canFire =
    me.cooldown === 0 &&
    distOpp <= LASER_RANGE &&
    Math.abs(angleDiff) < 0.21 &&
    !lineIntersectsPillars(me.pos, opp.pos);

  // Artificial Potential Field
  const kAtt = distOpp > 5.2 ? 3.2 : 0.8;
  const fAtt = [
    kAtt * (relOpp[0] / Math.max(distOpp, 1.0)),
    kAtt * (relOpp[1] / Math.max(distOpp, 1.0)),
  ];

  const fRep = [0.0, 0.0];
  const marginW = 2.8;
  const kWall = 11.0;

  if (me.pos[0] < marginW) {
    fRep[0] += kWall * (1.0 / Math.max(me.pos[0] - 0.5, 0.1) - 1.0 / marginW);
  } else if (me.pos[0] > ARENA_W - marginW) {
    fRep[0] -= kWall * (1.0 / Math.max(ARENA_W - 0.5 - me.pos[0], 0.1) - 1.0 / marginW);
  }

  if (me.pos[1] < marginW) {
    fRep[1] += kWall * (1.0 / Math.max(me.pos[1] - 0.5, 0.1) - 1.0 / marginW);
  } else if (me.pos[1] > ARENA_H - marginW) {
    fRep[1] -= kWall * (1.0 / Math.max(ARENA_H - 0.5 - me.pos[1], 0.1) - 1.0 / marginW);
  }

  const kPil = 9.5;
  for (let p = 0; p < PILLAR_CENTERS.length; p++) {
    const [cx, cy] = PILLAR_CENTERS[p];
    const r = PILLAR_RADII[p];
    const dx = me.pos[0] - cx;
    const dy = me.pos[1] - cy;
    const d = Math.sqrt(dx * dx + dy * dy);
    const distSurf = d - (r + 0.5);
    if (distSurf < 2.3) {
      const mag = kPil * (1.0 / Math.max(distSurf, 0.1) - 1.0 / 2.3);
      fRep[0] += mag * (dx / Math.max(d, 0.1));
      fRep[1] += mag * (dy / Math.max(d, 0.1));
    }
  }

  const clearLoS = !lineIntersectsPillars(me.pos, opp.pos);
  const desAngle =
    clearLoS && distOpp < LASER_RANGE * 0.9
      ? oppAngle
      : Math.atan2(fAtt[1] + fRep[1], fAtt[0] + fRep[0]);

  const steer = steerTowardAngle(me.theta, me.omega, desAngle);
  const thrust = Math.abs(steer) > 0.75 ? 0.35 : distOpp < 3.6 && clearLoS ? 0.25 : 0.82;
  return { thrust, steer, fire: canFire };
}
