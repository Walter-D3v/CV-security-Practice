import type { Handedness, HandDetection, Point } from "../vision/types";

/**
 * Dibujo en el aire con las manos.
 *
 * Gestos (el pulgar se ignora porque su detección es la menos fiable):
 *   - solo índice arriba      → "draw":  la punta del índice dibuja
 *   - índice + medio arriba   → "hover": mueve el cursor sin dibujar
 *   - mano abierta (4 dedos)  → "erase": borra alrededor del centro de la palma
 *   - cualquier otro          → "idle"
 *
 * Los trazos se guardan como vectores: así se pueden deshacer y redibujar a
 * cualquier tamaño. Cada mano (izquierda/derecha) tiene su propio lápiz.
 */

export type Gesture = "draw" | "hover" | "erase" | "idle";

export interface Stroke {
  mode: "draw" | "erase";
  color: string;
  width: number;
  points: Point[];
}

export interface PenCursor {
  hand: Handedness;
  gesture: Gesture;
  point: Point;
  /** Radio del cursor: grosor del trazo o tamaño del borrador. */
  radius: number;
  color: string;
}

export interface BrushOptions {
  color: string;
  width: number;
}

export interface AirCanvasOptions {
  /** Resultados consecutivos con el mismo gesto necesarios para cambiar de estado. */
  stableFrames?: number;
  /** Peso del punto nuevo en el suavizado exponencial (1 = sin suavizar). */
  smoothing?: number;
  /** Distancia mínima en px entre puntos consecutivos de un trazo. */
  minDistance?: number;
}

interface PenState {
  gesture: Gesture;
  candidate: Gesture;
  candidateCount: number;
  smoothed: Point | null;
  stroke: Stroke | null;
}

const dist = (a: Point, b: Point) => Math.hypot(a.x - b.x, a.y - b.y);

export function classifyGesture(fingers: boolean[]): Gesture {
  const [, index, middle, ring, pinky] = fingers;
  if (index && middle && ring && pinky) return "erase";
  if (index && !middle && !ring && !pinky) return "draw";
  if (index && middle && !ring && !pinky) return "hover";
  return "idle";
}

/** Centro aproximado de la palma: muñeca y bases de los cuatro dedos. */
function palmCenter(lm: Point[]): Point {
  const ids = [0, 5, 9, 13, 17];
  return {
    x: ids.reduce((s, i) => s + lm[i].x, 0) / ids.length,
    y: ids.reduce((s, i) => s + lm[i].y, 0) / ids.length,
  };
}

export class AirCanvas {
  /** Trazos terminados y en curso, en orden de dibujo. */
  readonly strokes: Stroke[] = [];
  private readonly pens = new Map<Handedness, PenState>();
  private readonly stableFrames: number;
  private readonly smoothing: number;
  private readonly minDistance: number;

  constructor(options: AirCanvasOptions = {}) {
    this.stableFrames = options.stableFrames ?? 2;
    this.smoothing = options.smoothing ?? 0.6;
    this.minDistance = options.minDistance ?? 2;
  }

  /**
   * Procesa las manos de un frame: actualiza gestos y trazos.
   * Devuelve un cursor por mano para dibujarlo en el overlay.
   */
  update(hands: HandDetection[], brush: BrushOptions): PenCursor[] {
    const seen = new Set<Handedness>();
    const cursors: PenCursor[] = [];

    for (const hand of hands) {
      if (seen.has(hand.handedness)) continue; // dos manos con la misma etiqueta: usar la primera
      seen.add(hand.handedness);
      const pen = this.pen(hand.handedness);

      // Cambio de gesto solo si se repite `stableFrames` veces seguidas.
      const raw = classifyGesture(hand.fingers);
      if (raw === pen.candidate) pen.candidateCount++;
      else {
        pen.candidate = raw;
        pen.candidateCount = 1;
      }
      if (pen.candidate !== pen.gesture && pen.candidateCount >= this.stableFrames) {
        this.endStroke(pen);
        pen.gesture = pen.candidate;
        pen.smoothed = null;
      }

      const lm = hand.landmarks;
      const erasing = pen.gesture === "erase";
      const target = erasing ? palmCenter(lm) : { x: lm[8].x, y: lm[8].y };
      pen.smoothed = pen.smoothed
        ? {
            x: pen.smoothed.x + (target.x - pen.smoothed.x) * this.smoothing,
            y: pen.smoothed.y + (target.y - pen.smoothed.y) * this.smoothing,
          }
        : target;
      const point = pen.smoothed;
      // El borrador escala con el tamaño aparente de la mano (muñeca → base del dedo medio).
      const radius = erasing ? Math.max(20, dist(lm[0], lm[9]) * 0.8) : brush.width / 2;

      // Solo se pinta si este frame confirma el gesto: en un frame dudoso (posible
      // cambio o lectura errónea) el lápiz espera, sin cortar ni alargar el trazo.
      if ((pen.gesture === "draw" || erasing) && raw === pen.gesture) {
        if (!pen.stroke) {
          pen.stroke = {
            mode: erasing ? "erase" : "draw",
            color: brush.color,
            width: erasing ? radius * 2 : brush.width,
            points: [],
          };
          this.strokes.push(pen.stroke);
        }
        const pts = pen.stroke.points;
        if (pts.length === 0 || dist(pts[pts.length - 1], point) >= this.minDistance) pts.push({ ...point });
      }

      cursors.push({ hand: hand.handedness, gesture: pen.gesture, point, radius, color: brush.color });
    }

    // Una mano que desaparece suelta el lápiz.
    for (const [handedness, pen] of this.pens) {
      if (!seen.has(handedness)) {
        this.endStroke(pen);
        this.pens.delete(handedness);
      }
    }
    return cursors;
  }

  /** Suelta todos los lápices (por ejemplo, al salir del modo dibujo). */
  release(): void {
    for (const pen of this.pens.values()) this.endStroke(pen);
    this.pens.clear();
  }

  /** Elimina el último trazo (de dibujo o de borrado). */
  undo(): void {
    this.release();
    this.strokes.pop();
  }

  clear(): void {
    this.release();
    this.strokes.length = 0;
  }

  private pen(hand: Handedness): PenState {
    let pen = this.pens.get(hand);
    if (!pen) {
      pen = { gesture: "idle", candidate: "idle", candidateCount: 0, smoothed: null, stroke: null };
      this.pens.set(hand, pen);
    }
    return pen;
  }

  /** Cierra el trazo en curso (uno de un solo punto se conserva y se dibuja como punto). */
  private endStroke(pen: PenState) {
    pen.stroke = null;
  }
}

/** Dibuja todos los trazos; los de borrado quitan píxeles de lo ya dibujado. */
export function renderStrokes(ctx: CanvasRenderingContext2D, strokes: Stroke[]): void {
  ctx.clearRect(0, 0, ctx.canvas.width, ctx.canvas.height);
  ctx.lineCap = "round";
  ctx.lineJoin = "round";
  for (const s of strokes) {
    const pts = s.points;
    if (pts.length === 0) continue;
    ctx.globalCompositeOperation = s.mode === "erase" ? "destination-out" : "source-over";
    ctx.strokeStyle = s.color;
    ctx.fillStyle = s.color;
    ctx.lineWidth = s.width;

    if (pts.length === 1) {
      ctx.beginPath();
      ctx.arc(pts[0].x, pts[0].y, s.width / 2, 0, Math.PI * 2);
      ctx.fill();
      continue;
    }
    // Curvas cuadráticas entre puntos medios: trazo suave aunque lleguen pocos puntos por segundo.
    ctx.beginPath();
    ctx.moveTo(pts[0].x, pts[0].y);
    for (let i = 1; i < pts.length - 1; i++) {
      const mx = (pts[i].x + pts[i + 1].x) / 2;
      const my = (pts[i].y + pts[i + 1].y) / 2;
      ctx.quadraticCurveTo(pts[i].x, pts[i].y, mx, my);
    }
    const last = pts[pts.length - 1];
    ctx.lineTo(last.x, last.y);
    ctx.stroke();
  }
  ctx.globalCompositeOperation = "source-over";
}

export const GESTURE_LABEL: Record<Gesture, string> = {
  draw: "☝️ Dibujando",
  hover: "✌️ Moviendo",
  erase: "🖐️ Borrando",
  idle: "✊ Pausa",
};

/** Cursores de los lápices sobre el overlay, con el gesto reconocido. */
export function drawCursors(ctx: CanvasRenderingContext2D, cursors: PenCursor[]): void {
  for (const c of cursors) {
    ctx.save();
    // Etiqueta del gesto, para saber qué está leyendo la app.
    const text = GESTURE_LABEL[c.gesture];
    ctx.font = "600 13px ui-sans-serif, system-ui, sans-serif";
    const tw = ctx.measureText(text).width + 12;
    const tx = c.point.x + Math.max(c.radius, 4) + 8;
    const ty = c.point.y - 10;
    ctx.fillStyle = "rgba(0,0,0,0.65)";
    ctx.fillRect(tx, ty - 2, tw, 22);
    ctx.fillStyle = "#ffffff";
    ctx.fillText(text, tx + 6, ty + 14);

    ctx.beginPath();
    ctx.arc(c.point.x, c.point.y, Math.max(c.radius, 4), 0, Math.PI * 2);
    if (c.gesture === "draw") {
      ctx.fillStyle = c.color;
      ctx.fill();
      ctx.lineWidth = 2;
      ctx.strokeStyle = "#ffffff";
      ctx.stroke();
    } else if (c.gesture === "erase") {
      ctx.setLineDash([6, 4]);
      ctx.lineWidth = 2;
      ctx.strokeStyle = "#ffffff";
      ctx.fillStyle = "rgba(255,255,255,0.15)";
      ctx.fill();
      ctx.stroke();
    } else {
      ctx.lineWidth = 2;
      ctx.strokeStyle = c.gesture === "hover" ? c.color : "rgba(255,255,255,0.5)";
      ctx.stroke();
    }
    ctx.restore();
  }
}
