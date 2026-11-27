/**
 * Dual W3C Gamepad API Hub (`navigator.getGamepads()`):
 * - Supports 1 or 2 standard gamepads (Xbox, DualSense, Switch Pro, generic USB/BT)
 * - Left Stick / D-Pad -> moveX, moveY
 * - Right Stick -> 360° stickAimX, stickAimY
 * - A (0) / RT (7) -> primary; B (1) / LT (6) -> secondary; RB (5) / LB (4) -> dash; X (2) / Y (3) -> skill
 * - Start (9) -> restart trigger
 * - Haptic vibration via `vibrationActuator.playEffect("dual-rumble", ...)`
 */

export interface GamepadSample {
  connected: boolean;
  id: string;
  moveX: number;
  moveY: number;
  stickAimX: number;
  stickAimY: number;
  primary: boolean;
  secondary: boolean;
  dash: boolean;
  skill: boolean;
  startPressed: boolean;
}

const DEADZONE = 0.22;

function applyDeadzone(v: number): number {
  if (Math.abs(v) < DEADZONE) return 0;
  const s = (Math.abs(v) - DEADZONE) / (1 - DEADZONE);
  return Math.sign(v) * Math.min(1, s);
}

function emptyPad(): GamepadSample {
  return {
    connected: false,
    id: "",
    moveX: 0,
    moveY: 0,
    stickAimX: 0,
    stickAimY: 0,
    primary: false,
    secondary: false,
    dash: false,
    skill: false,
    startPressed: false,
  };
}

export class GamepadHub {
  private prevStart = [false, false];
  private connectedPads: Gamepad[] = [];

  public poll(): [GamepadSample, GamepadSample, number] {
    const raw = typeof navigator !== "undefined" && navigator.getGamepads ? navigator.getGamepads() : [];
    const active: Gamepad[] = [];
    for (let i = 0; i < raw.length; i++) {
      const gp = raw[i];
      if (gp && gp.connected) active.push(gp);
    }
    this.connectedPads = active;

    const readOne = (slot: 0 | 1): GamepadSample => {
      const gp = active[slot];
      if (!gp) {
        this.prevStart[slot] = false;
        return emptyPad();
      }
      const ax = gp.axes || [];
      const b = gp.buttons || [];
      const pressed = (idx: number) => Boolean(b[idx] && (b[idx].pressed || b[idx].value > 0.45));

      let mx = applyDeadzone(ax[0] ?? 0);
      let my = applyDeadzone(ax[1] ?? 0);
      if (pressed(14)) mx = -1;
      if (pressed(15)) mx = 1;
      if (pressed(12)) my = -1;
      if (pressed(13)) my = 1;

      const rx = applyDeadzone(ax[2] ?? 0);
      const ry = applyDeadzone(ax[3] ?? 0);

      const startNow = pressed(9);
      const startPressed = startNow && !this.prevStart[slot];
      this.prevStart[slot] = startNow;

      return {
        connected: true,
        id: gp.id,
        moveX: mx,
        moveY: my,
        stickAimX: rx,
        stickAimY: ry,
        primary: pressed(0) || pressed(7),
        secondary: pressed(1) || pressed(6),
        dash: pressed(5) || pressed(4),
        skill: pressed(2) || pressed(3),
        startPressed,
      };
    };

    return [readOne(0), readOne(1), active.length];
  }

  public rumble(slot: 0 | 1, strength: number, durationMs = 95): void {
    if (strength <= 0.04) return;
    const gp = this.connectedPads[slot];
    if (!gp) return;
    const act = (gp as Gamepad & {
      vibrationActuator?: {
        playEffect?: (type: string, params: Record<string, number>) => Promise<void>;
      };
    }).vibrationActuator;
    if (act && typeof act.playEffect === "function") {
      const mag = Math.min(1, Math.max(0.08, strength));
      act
        .playEffect("dual-rumble", {
          startDelay: 0,
          duration: durationMs,
          weakMagnitude: mag * 0.7,
          strongMagnitude: mag,
        })
        .catch(() => {});
    }
  }
}
