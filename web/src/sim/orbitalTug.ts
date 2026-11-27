/**
 * Pure TypeScript client-side simulation mirror for Orbital Tug (orbital_tug_v2).
 * Continuous 2D rigid-body impulse collision dynamics, Baumgarte penetration stabilization,
 * dual cooperative thruster tugs transporting heavy cargo to orbital docking port,
 * and coordinated flanking push partner AI.
 */

import { SimEvent } from "./blastArena";

export const ARENA_WIDTH = 20.0;
export const ARENA_HEIGHT = 20.0;
export const TUG_MAX_STEPS = 1500; // 60s at 25Hz real-time physics!
export const DT = 0.04;

export const LINEAR_DRAG = 0.22;
export const ANGULAR_DRAG = 2.4;
export const RESTITUTION = 0.4;
export const BAUMGARTE_BETA = 0.5;
export const WALL_RESTITUTION = 0.5;

export const F_MAIN = 10.0;
export const F_REVERSE = 5.5;
export const TORQUE_STEER = 1.8;
export const F_BOOST = 17.5;

export const DOCK_RADIUS = 2.6;
export const DOCK_MAX_SPEED = 1.6;
export const DOCK_PROGRESS_RATE = 0.018;
export const DOCK_DECAY_RATE = 0.006;

export interface TugMultiControl {
  thrust: number; // [-1, 1]
  steer: number;  // [-1, 1] (-1 = counter-clockwise / left, +1 = clockwise / right)
  boost: boolean;
}

export type TugActionInput = number | TugMultiControl;

// Actions matching JaxMARL Discrete(6)
export const ACTION_NOOP = 0;
export const ACTION_UP = 1;       // Main Thruster
export const ACTION_DOWN = 2;     // Reverse Thruster
export const ACTION_LEFT = 3;     // Steer Left / Rotate CCW
export const ACTION_RIGHT = 4;    // Steer Right / Rotate CW
export const ACTION_INTERACT = 5; // Boost Thruster

export interface RigidBody {
  pos: [number, number];
  vel: [number, number];
  angle: number;
  angVel: number;
  mass: number;
  invMass: number;
  radius: number;
  inertia: number;
  invInertia: number;
}

export interface TugSimState {
  stepCount: number;
  bodies: [RigidBody, RigidBody, RigidBody]; // 0: Tug0, 1: Tug1, 2: Cargo
  prevBodies: [RigidBody, RigidBody, RigidBody];
  targetDockPos: [number, number];
  dockedProgress: number; // [0, 1]
  score: number;
  deliveries: number;
  docked: boolean;
  done: boolean;
}

function createBody(x: number, y: number, angle: number, mass: number, radius: number): RigidBody {
  const inertia = 0.5 * mass * radius * radius;
  return {
    pos: [x, y],
    vel: [0, 0],
    angle,
    angVel: 0,
    mass,
    invMass: 1.0 / mass,
    radius,
    inertia,
    invInertia: 1.0 / (inertia + 1e-6),
  };
}

export function createTugState(): TugSimState {
  const tug0 = createBody(8.0, 10.0, 0.0, 1.0, 0.5);
  const tug1 = createBody(8.0, 12.0, 0.0, 1.0, 0.5);
  const cargo = createBody(10.0, 11.0, 0.0, 10.0, 1.2);

  return {
    stepCount: 0,
    bodies: [tug0, tug1, cargo],
    prevBodies: [{ ...tug0 }, { ...tug1 }, { ...cargo }],
    targetDockPos: [16.5, 16.5],
    dockedProgress: 0.0,
    score: 0,
    deliveries: 0,
    docked: false,
    done: false,
  };
}

export function steerTugTowardAngle(angle: number, angVel: number, targetAngle: number): number {
  let diff = targetAngle - angle;
  while (diff > Math.PI) diff -= 2 * Math.PI;
  while (diff < -Math.PI) diff += 2 * Math.PI;
  const raw = diff * 3.4 - angVel * 0.22;
  return Math.max(-1.0, Math.min(1.0, raw));
}

export function stepTug(
  state: TugSimState,
  a0: TugActionInput,
  a1: TugActionInput,
): { state: TugSimState; events: SimEvent[] } {
  const events: SimEvent[] = [];
  const actions: [TugActionInput, TugActionInput] = [a0, a1];

  const bodies: [RigidBody, RigidBody, RigidBody] = [
    {
      ...state.bodies[0],
      pos: [state.bodies[0].pos[0], state.bodies[0].pos[1]],
      vel: [state.bodies[0].vel[0], state.bodies[0].vel[1]],
    },
    {
      ...state.bodies[1],
      pos: [state.bodies[1].pos[0], state.bodies[1].pos[1]],
      vel: [state.bodies[1].vel[0], state.bodies[1].vel[1]],
    },
    {
      ...state.bodies[2],
      pos: [state.bodies[2].pos[0], state.bodies[2].pos[1]],
      vel: [state.bodies[2].vel[0], state.bodies[2].vel[1]],
    },
  ];

  // 1. Actuation for Tug 0 and Tug 1
  for (let i = 0; i < 2; i++) {
    const act = actions[i];
    const b = bodies[i];
    let thrust = 0.0;
    let torque = 0.0;

    if (typeof act === "number") {
      if (act === ACTION_UP) thrust = F_MAIN;
      else if (act === ACTION_DOWN) thrust = -F_REVERSE;
      else if (act === ACTION_LEFT) torque = -TORQUE_STEER;  // CCW = screen Left!
      else if (act === ACTION_RIGHT) torque = TORQUE_STEER;  // CW = screen Right!
      else if (act === ACTION_INTERACT) thrust = F_BOOST;
    } else {
      const clampedSteer = Math.max(-1.0, Math.min(1.0, act.steer));
      torque = clampedSteer * TORQUE_STEER;
      if (act.boost) {
        thrust = F_BOOST;
      } else if (act.thrust >= 0) {
        thrust = Math.min(1.0, act.thrust) * F_MAIN;
      } else {
        thrust = Math.max(-1.0, act.thrust) * F_REVERSE;
      }
    }

    const fx = thrust * Math.cos(b.angle);
    const fy = thrust * Math.sin(b.angle);

    b.vel[0] += (fx * b.invMass - LINEAR_DRAG * b.vel[0]) * DT;
    b.vel[1] += (fy * b.invMass - LINEAR_DRAG * b.vel[1]) * DT;
    b.pos[0] += b.vel[0] * DT;
    b.pos[1] += b.vel[1] * DT;

    b.angVel += (torque * b.invInertia - ANGULAR_DRAG * b.angVel) * DT;
    b.angle += b.angVel * DT;
    while (b.angle > Math.PI) b.angle -= 2 * Math.PI;
    while (b.angle < -Math.PI) b.angle += 2 * Math.PI;
  }

  // Cargo passive damping & displacement
  const cargo = bodies[2];
  cargo.vel[0] += -LINEAR_DRAG * cargo.vel[0] * DT;
  cargo.vel[1] += -LINEAR_DRAG * cargo.vel[1] * DT;
  cargo.pos[0] += cargo.vel[0] * DT;
  cargo.pos[1] += cargo.vel[1] * DT;

  cargo.angVel += -ANGULAR_DRAG * cargo.angVel * DT;
  cargo.angle += cargo.angVel * DT;

  // 2. Pairwise Rigid-Body Impulse Collision Resolution & Baumgarte Projection
  const numBodies = 3;
  for (let iter = 0; iter < 2; iter++) {
    for (let i = 0; i < numBodies; i++) {
      for (let j = i + 1; j < numBodies; j++) {
        const bi = bodies[i];
        const bj = bodies[j];
        const dx = bj.pos[0] - bi.pos[0];
        const dy = bj.pos[1] - bi.pos[1];
        const dist = Math.sqrt(dx * dx + dy * dy) + 1e-6;
        const minDist = bi.radius + bj.radius;
        const overlap = minDist - dist;

        if (overlap > 0) {
          const nx = dx / dist;
          const ny = dy / dist;

          // Baumgarte positional penetration stabilization
          const totalMass = bi.mass + bj.mass;
          const shiftI = (bj.mass / totalMass) * overlap * BAUMGARTE_BETA;
          const shiftJ = (bi.mass / totalMass) * overlap * BAUMGARTE_BETA;
          bi.pos[0] -= nx * shiftI;
          bi.pos[1] -= ny * shiftI;
          bj.pos[0] += nx * shiftJ;
          bj.pos[1] += ny * shiftJ;

          // Relative velocity and impulse
          const rvx = bj.vel[0] - bi.vel[0];
          const rvy = bj.vel[1] - bi.vel[1];
          const vn = rvx * nx + rvy * ny;

          if (vn < 0) {
            const jMag = (-(1 + RESTITUTION) * vn) / (bi.invMass + bj.invMass);
            bi.vel[0] -= nx * jMag * bi.invMass;
            bi.vel[1] -= ny * jMag * bi.invMass;
            bj.vel[0] += nx * jMag * bj.invMass;
            bj.vel[1] += ny * jMag * bj.invMass;
          }
        }
      }
    }
  }

  // 3. Boundary collision restitution for all 3 bodies
  for (let i = 0; i < numBodies; i++) {
    const b = bodies[i];
    if (b.pos[0] < b.radius) {
      b.pos[0] = b.radius;
      b.vel[0] = -b.vel[0] * WALL_RESTITUTION;
    } else if (b.pos[0] > ARENA_WIDTH - b.radius) {
      b.pos[0] = ARENA_WIDTH - b.radius;
      b.vel[0] = -b.vel[0] * WALL_RESTITUTION;
    }
    if (b.pos[1] < b.radius) {
      b.pos[1] = b.radius;
      b.vel[1] = -b.vel[1] * WALL_RESTITUTION;
    } else if (b.pos[1] > ARENA_HEIGHT - b.radius) {
      b.pos[1] = ARENA_HEIGHT - b.radius;
      b.vel[1] = -b.vel[1] * WALL_RESTITUTION;
    }
  }

  // 4. Docking Progress & Goal Delivery
  let score = state.score;
  let deliveries = state.deliveries;
  let dockedProgress = state.dockedProgress;
  let targetDockPos = state.targetDockPos;

  const toDockX = targetDockPos[0] - cargo.pos[0];
  const toDockY = targetDockPos[1] - cargo.pos[1];
  const dockDist = Math.sqrt(toDockX * toDockX + toDockY * toDockY);
  const cargoSpeed = Math.sqrt(cargo.vel[0] * cargo.vel[0] + cargo.vel[1] * cargo.vel[1]);

  let isDockedNow = false;
  if (dockDist <= DOCK_RADIUS && cargoSpeed <= DOCK_MAX_SPEED) {
    isDockedNow = true;
    dockedProgress = Math.min(1.0, dockedProgress + DOCK_PROGRESS_RATE);
    events.push({
      kind: "dock_progress",
      x: cargo.pos[0],
      y: cargo.pos[1],
      value: Math.round(dockedProgress * 100),
    });
  } else {
    dockedProgress = Math.max(0.0, dockedProgress - DOCK_DECAY_RATE);
  }

  if (dockedProgress >= 1.0) {
    deliveries++;
    score += 100;
    dockedProgress = 0.0;
    events.push({ kind: "dock_complete", x: targetDockPos[0], y: targetDockPos[1], value: 100 });
    // Symmetrically switch dock port or relocate
    targetDockPos =
      targetDockPos[0] > 10.0 ? [3.5, 3.5] : [16.5, 16.5];
  }

  const done = state.stepCount + 1 >= TUG_MAX_STEPS;

  return {
    state: {
      stepCount: state.stepCount + 1,
      bodies,
      prevBodies: [
        { ...state.bodies[0], pos: [...state.bodies[0].pos] },
        { ...state.bodies[1], pos: [...state.bodies[1].pos] },
        { ...state.bodies[2], pos: [...state.bodies[2].pos] },
      ],
      targetDockPos,
      dockedProgress,
      score,
      deliveries,
      docked: isDockedNow,
      done,
    },
    events,
  };
}

/**
 * Coordinated Flanking Push Heuristic AI Partner:
 * - Computes push vector from cargo to target docking bay
 * - Positions tug symmetrically behind cargo flank (agent 0 left flank, agent 1 right flank)
 * - Aligns heading with push vector and delivers coordinated continuous thrust
 */
export function chooseTugPartnerAction(state: TugSimState, agentIdx: number): TugMultiControl {
  const cargo = state.bodies[2];
  const dockPos = state.targetDockPos;
  const me = state.bodies[agentIdx];

  const dockVec = [dockPos[0] - cargo.pos[0], dockPos[1] - cargo.pos[1]];
  const dockDist = Math.sqrt(dockVec[0] * dockVec[0] + dockVec[1] * dockVec[1]);
  const dockDir =
    dockDist > 1e-4 ? [dockVec[0] / dockDist, dockVec[1] / dockDist] : [1.0, 0.0];
  const pushAngle = Math.atan2(dockDir[1], dockDir[0]);

  const perp = [-dockDir[1], dockDir[0]];
  const lateralSign = agentIdx === 0 ? -1.0 : 1.0;
  const targetPos = [
    cargo.pos[0] - dockDir[0] * 1.7 + perp[0] * (lateralSign * 0.8),
    cargo.pos[1] - dockDir[1] * 1.7 + perp[1] * (lateralSign * 0.8),
  ];

  const dx = cargo.pos[0] - me.pos[0];
  const dy = cargo.pos[1] - me.pos[1];
  const distToCargo = Math.sqrt(dx * dx + dy * dy);
  const projBehind = (me.pos[0] - cargo.pos[0]) * dockDir[0] + (me.pos[1] - cargo.pos[1]) * dockDir[1];
  const inPushPosition = distToCargo < 2.5 && projBehind < -0.35;

  if (inPushPosition) {
    const steer = steerTugTowardAngle(me.angle, me.angVel, pushAngle);
    const cargoSpeed = Math.sqrt(cargo.vel[0] * cargo.vel[0] + cargo.vel[1] * cargo.vel[1]);
    if (dockDist <= DOCK_RADIUS && cargoSpeed > 0.7) {
      return { thrust: 0.0, steer, boost: false };
    }
    return {
      thrust: Math.abs(steer) > 0.65 ? 0.35 : 0.95,
      steer,
      boost: dockDist > 6.5 && Math.abs(steer) < 0.25,
    };
  }

  const toTgt = [targetPos[0] - me.pos[0], targetPos[1] - me.pos[1]];
  const distTgt = Math.sqrt(toTgt[0] * toTgt[0] + toTgt[1] * toTgt[1]);
  const desAngle = Math.atan2(toTgt[1], toTgt[0]);
  const steer = steerTugTowardAngle(me.angle, me.angVel, desAngle);
  return {
    thrust: Math.abs(steer) > 0.7 ? 0.25 : distTgt > 2.0 ? 0.85 : 0.55,
    steer,
    boost: false,
  };
}
