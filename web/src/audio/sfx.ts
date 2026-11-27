/**
 * Procedural Arcade WebAudio Synthesizer (ZzFX-inspired zero-dependency audio engine).
 * Instant <0.1ms synthesis: zero external MP3/WAV network latency on GitHub Pages!
 */

class ArcadeSfx {
  private ctx: AudioContext | null = null;
  public muted = false;

  private ensureCtx(): AudioContext | null {
    if (this.muted || typeof window === "undefined") return null;
    if (!this.ctx) {
      const Ctor = window.AudioContext || (window as unknown as { webkitAudioContext: typeof AudioContext }).webkitAudioContext;
      if (!Ctor) return null;
      this.ctx = new Ctor();
    }
    if (this.ctx.state === "suspended") {
      void this.ctx.resume();
    }
    return this.ctx;
  }

  public unlock(): void {
    this.ensureCtx();
  }

  public toggleMute(): boolean {
    this.muted = !this.muted;
    return this.muted;
  }

  public get enabled(): boolean {
    return !this.muted;
  }

  public set enabled(v: boolean) {
    this.muted = !v;
  }

  private tone(
    freqStart: number,
    freqEnd: number,
    duration: number,
    type: OscillatorType = "triangle",
    gainPeak = 0.14,
    delay = 0,
  ): void {
    const ctx = this.ensureCtx();
    if (!ctx) return;
    const t0 = ctx.currentTime + delay;
    const osc = ctx.createOscillator();
    const gain = ctx.createGain();
    osc.type = type;
    osc.frequency.setValueAtTime(freqStart, t0);
    osc.frequency.exponentialRampToValueAtTime(Math.max(20, freqEnd), t0 + duration);

    gain.gain.setValueAtTime(0.0001, t0);
    gain.gain.linearRampToValueAtTime(gainPeak, t0 + Math.min(0.015, duration * 0.25));
    gain.gain.exponentialRampToValueAtTime(0.0001, t0 + duration);

    osc.connect(gain);
    gain.connect(ctx.destination);
    osc.start(t0);
    osc.stop(t0 + duration + 0.01);
  }

  public pickup(): void {
    this.tone(360, 680, 0.085, "triangle", 0.13);
  }

  public place(): void {
    this.tone(420, 250, 0.08, "sine", 0.12);
  }

  public switchGate(): void {
    this.tone(520, 780, 0.06, "square", 0.07);
  }

  public switchFlip(): void {
    this.switchGate();
  }

  public laser(): void {
    this.tone(920, 280, 0.09, "sawtooth", 0.10);
  }

  public explosion(): void {
    this.zap();
  }

  public unjam(): void {
    this.tone(240, 540, 0.09, "sawtooth", 0.09, 0);
    this.tone(540, 820, 0.11, "triangle", 0.11, 0.06);
  }

  public craft(): void {
    this.tone(440, 660, 0.09, "triangle", 0.12, 0);
    this.tone(660, 990, 0.14, "sine", 0.13, 0.06);
  }

  public deliver(combo: number): void {
    const mult = 1 + Math.min(combo, 4) * 0.08;
    this.tone(523.25 * mult, 659.25 * mult, 0.10, "triangle", 0.15, 0);
    this.tone(659.25 * mult, 783.99 * mult, 0.11, "triangle", 0.15, 0.07);
    this.tone(1046.5 * mult, 1318.5 * mult, 0.22, "sine", 0.16, 0.14);
  }

  public overdrive(): void {
    this.tone(220, 880, 0.24, "sawtooth", 0.10, 0);
    this.tone(440, 1320, 0.26, "triangle", 0.12, 0.05);
  }

  public zap(): void {
    this.tone(190, 68, 0.18, "sawtooth", 0.14, 0);
    this.tone(145, 52, 0.18, "square", 0.09, 0.02);
  }

  public tickUrgent(): void {
    this.tone(880, 740, 0.045, "sine", 0.07);
  }

  public finishRank(): void {
    this.tone(523.25, 523.25, 0.11, "triangle", 0.14, 0.0);
    this.tone(659.25, 659.25, 0.11, "triangle", 0.14, 0.10);
    this.tone(783.99, 783.99, 0.12, "triangle", 0.14, 0.20);
    this.tone(1046.5, 1046.5, 0.32, "sine", 0.17, 0.31);
  }
}

export const sfx = new ArcadeSfx();
