import type { InferenceModel } from "./inference";
import type { Box, CV, HandDetection, Mat, Point, Point3D } from "./types";

/**
 * Detección de manos en dos etapas, portado del OpenCV Model Zoo
 * (palm_detection_mediapipe + handpose_estimation_mediapipe):
 *   1. Un detector de palmas (SSD, 192×192) encuentra cada mano y 7 puntos de la palma.
 *   2. Se recorta y endereza cada mano y un segundo modelo (224×224) estima 21 puntos.
 *
 * El preprocesamiento es siempre OpenCV; la inferencia la hace un InferenceModel
 * (OpenCV DNN u onnxruntime-web). Los modelos se usan en su versión NCHW (ver
 * scripts/prepare-models.mjs) para alimentarlos con cv.blobFromImage.
 *
 * Lateralidad: verificado con fotos de una mano derecha (palma visible), el modelo
 * devuelve "Right" (>0.5) sobre la imagen sin espejar. Si el frame se voltea
 * horizontalmente (vista selfie), hay que indicarlo con `mirroredInput`.
 */

export interface HandDetectorOptions {
  /** Confianza mínima del detector de palmas. */
  palmScoreThreshold?: number;
  palmNmsThreshold?: number;
  /** Confianza mínima del estimador de puntos para aceptar una mano. */
  handScoreThreshold?: number;
  maxHands?: number;
  /**
   * Reutiliza los puntos del frame anterior para ubicar la mano y omitir el
   * detector de palmas (la etapa más costosa), como hace MediaPipe.
   */
  tracking?: boolean;
  /** Cada cuántos frames se buscan manos nuevas mientras se sigue alguna. */
  redetectInterval?: number;
  /** true si el frame llega volteado horizontalmente; invierte izquierda/derecha. */
  mirroredInput?: boolean;
}

/** Índices de los 21 puntos que equivalen a los 7 puntos del detector de palmas. */
const PALM_LANDMARK_IDS = [0, 5, 9, 13, 17, 1, 2];

const PALM_SIZE = 192;
const HAND_SIZE = 224;

/** Conexiones entre los 21 puntos de la mano, para dibujar el esqueleto. */
export const HAND_CONNECTIONS: ReadonlyArray<readonly [number, number]> = [
  [0, 1], [1, 2], [2, 3], [3, 4],
  [0, 5], [5, 6], [6, 7], [7, 8],
  [5, 9], [9, 10], [10, 11], [11, 12],
  [9, 13], [13, 14], [14, 15], [15, 16],
  [13, 17], [0, 17], [17, 18], [18, 19], [19, 20],
];

interface Palm {
  /** x1, y1, x2, y2 en coordenadas del frame. */
  box: [number, number, number, number];
  /** 7 puntos: base de los 5 dedos + 2 de la base de la palma. */
  landmarks: Point[];
  score: number;
}

/** Anclas SSD del detector de palmas: 24×24×2 + 12×12×6 = 2016. */
export function generatePalmAnchors(): Float32Array {
  const layers = [
    { grid: 24, perCell: 2 },
    { grid: 12, perCell: 6 },
  ];
  const anchors: number[] = [];
  for (const { grid, perCell } of layers) {
    for (let y = 0; y < grid; y++) {
      for (let x = 0; x < grid; x++) {
        for (let k = 0; k < perCell; k++) anchors.push((x + 0.5) / grid, (y + 0.5) / grid);
      }
    }
  }
  return Float32Array.from(anchors);
}

function iou(a: Palm["box"], b: Palm["box"]): number {
  const ix = Math.max(0, Math.min(a[2], b[2]) - Math.max(a[0], b[0]));
  const iy = Math.max(0, Math.min(a[3], b[3]) - Math.max(a[1], b[1]));
  const inter = ix * iy;
  const union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter;
  return union > 0 ? inter / union : 0;
}

function nms(palms: Palm[], threshold: number, limit: number): Palm[] {
  const sorted = [...palms].sort((a, b) => b.score - a.score);
  const kept: Palm[] = [];
  for (const p of sorted) {
    if (kept.every((k) => iou(k.box, p.box) <= threshold)) kept.push(p);
    if (kept.length >= limit) break;
  }
  return kept;
}

/** Heurística de dedos extendidos a partir de los 21 puntos. */
/** Ángulo en grados entre los vectores a→b y c→d, en 3D. */
function angleBetween(a: Point3D, b: Point3D, c: Point3D, d: Point3D): number {
  const v1 = [b.x - a.x, b.y - a.y, b.z - a.z];
  const v2 = [d.x - c.x, d.y - c.y, d.z - c.z];
  const n = Math.hypot(...v1) * Math.hypot(...v2);
  if (n === 0) return 180;
  const cos = (v1[0] * v2[0] + v1[1] * v2[1] + v1[2] * v2[2]) / n;
  return (Math.acos(Math.min(1, Math.max(-1, cos))) * 180) / Math.PI;
}

/**
 * Dedos extendidos según lo recto que está cada dedo: ángulo entre la primera
 * falange (base → PIP) y la última (DIP → punta). No depende de la orientación,
 * así que funciona también con el dedo apuntando a la cámara (en escorzo).
 * En las fotos de prueba: extendido ≤ 16°, doblado ≥ 90°.
 */
export function extendedFingers(lm: Point3D[]): boolean[] {
  const thumb = angleBetween(lm[1], lm[2], lm[3], lm[4]) < 45;
  const others = [5, 9, 13, 17].map((base) => angleBetween(lm[base], lm[base + 1], lm[base + 2], lm[base + 3]) < 60);
  return [thumb, ...others];
}

export class HandDetector {
  private readonly cv: CV;
  private readonly palmModel: InferenceModel;
  private readonly handModel: InferenceModel;
  private readonly anchors = generatePalmAnchors();
  private readonly palmScoreThreshold: number;
  private readonly palmNmsThreshold: number;
  private readonly handScoreThreshold: number;
  private readonly maxHands: number;
  private readonly tracking: boolean;
  private readonly redetectInterval: number;
  private readonly mirroredInput: boolean;
  private tracked: HandDetection[] = [];
  private frame = 0;

  /**
   * @param palmModel detector de palmas (entrada NCHW 1×3×192×192)
   * @param handModel estimador de puntos (entrada NCHW 1×3×224×224)
   */
  constructor(cv: CV, palmModel: InferenceModel, handModel: InferenceModel, options: HandDetectorOptions = {}) {
    this.cv = cv;
    this.palmModel = palmModel;
    this.handModel = handModel;
    this.palmScoreThreshold = options.palmScoreThreshold ?? 0.5;
    this.palmNmsThreshold = options.palmNmsThreshold ?? 0.3;
    this.handScoreThreshold = options.handScoreThreshold ?? 0.8;
    this.maxHands = options.maxHands ?? 2;
    this.tracking = options.tracking ?? true;
    this.redetectInterval = options.redetectInterval ?? 10;
    this.mirroredInput = options.mirroredInput ?? false;
  }

  /** @param rgba frame CV_8UC4, idealmente ya espejado (vista selfie). */
  async detect(rgba: Mat): Promise<HandDetection[]> {
    const cv = this.cv;
    const rgb = new cv.Mat();
    try {
      cv.cvtColor(rgba, rgb, cv.COLOR_RGBA2RGB);
      this.frame++;

      // 1. Seguir las manos del frame anterior sin pasar por el detector de palmas.
      let hands: HandDetection[] = [];
      if (this.tracking) {
        for (const prev of this.tracked) {
          const hand = await this.estimateHand(rgb, palmFromLandmarks(prev.landmarks));
          if (hand) hands.push(hand);
        }
        hands = dedupeHands(hands);
      }

      // 2. Buscar manos nuevas si no hay ninguna o, cada N frames, si caben más.
      const shouldDetect =
        hands.length === 0 || (hands.length < this.maxHands && this.frame % this.redetectInterval === 0);
      if (shouldDetect) {
        for (const palm of await this.detectPalms(rgb)) {
          if (hands.length >= this.maxHands) break;
          const cx = (palm.box[0] + palm.box[2]) / 2;
          const cy = (palm.box[1] + palm.box[3]) / 2;
          if (hands.some((h) => contains(h.box, cx, cy))) continue; // ya seguida
          const hand = await this.estimateHand(rgb, palm);
          if (hand) hands.push(hand);
        }
      }

      this.tracked = this.tracking ? hands : [];
      return hands;
    } finally {
      rgb.delete();
    }
  }

  /** Olvida las manos seguidas (por ejemplo, al reiniciar la cámara). */
  reset(): void {
    this.tracked = [];
    this.frame = 0;
  }

  dispose(): void {
    this.palmModel.dispose();
    this.handModel.dispose();
  }

  private async detectPalms(rgb: Mat): Promise<Palm[]> {
    const cv = this.cv;
    const W = rgb.cols;
    const H = rgb.rows;
    const ratio = Math.min(PALM_SIZE / H, PALM_SIZE / W);
    const rw = Math.trunc(W * ratio);
    const rh = Math.trunc(H * ratio);
    const padW = PALM_SIZE - rw;
    const padH = PALM_SIZE - rh;
    const left = Math.floor(padW / 2);
    const top = Math.floor(padH / 2);

    const resized = new cv.Mat();
    const padded = new cv.Mat();
    let blob: Mat = null;
    let raw: Float32Array;
    let logits: Float32Array;
    try {
      cv.resize(rgb, resized, new cv.Size(rw, rh), 0, 0, cv.INTER_LINEAR);
      cv.copyMakeBorder(resized, padded, top, padH - top, left, padW - left, cv.BORDER_CONSTANT, new cv.Scalar(0, 0, 0, 0));
      blob = cv.blobFromImage(padded, 1 / 255, new cv.Size(PALM_SIZE, PALM_SIZE), new cv.Scalar(0, 0, 0, 0), false, false);
      [raw, logits] = await this.palmModel.run(blob);
    } finally {
      resized.delete();
      padded.delete();
      blob?.delete();
    }

    const padX = Math.trunc(left / ratio);
    const padY = Math.trunc(top / ratio);
    const scale = Math.max(W, H);
    const candidates: Palm[] = [];
    for (let i = 0; i < logits.length; i++) {
      const score = 1 / (1 + Math.exp(-logits[i]));
      if (score < this.palmScoreThreshold) continue;
      const o = i * 18;
      const ax = this.anchors[i * 2];
      const ay = this.anchors[i * 2 + 1];
      const cx = raw[o] / PALM_SIZE + ax;
      const cy = raw[o + 1] / PALM_SIZE + ay;
      const w = raw[o + 2] / PALM_SIZE;
      const h = raw[o + 3] / PALM_SIZE;
      const landmarks: Point[] = [];
      for (let k = 0; k < 7; k++) {
        landmarks.push({
          x: (raw[o + 4 + k * 2] / PALM_SIZE + ax) * scale - padX,
          y: (raw[o + 5 + k * 2] / PALM_SIZE + ay) * scale - padY,
        });
      }
      candidates.push({
        box: [
          (cx - w / 2) * scale - padX,
          (cy - h / 2) * scale - padY,
          (cx + w / 2) * scale - padX,
          (cy + h / 2) * scale - padY,
        ],
        landmarks,
        score,
      });
    }
    return nms(candidates, this.palmNmsThreshold, this.maxHands);
  }

  /**
   * Recorta una región ampliada alrededor de la caja y la rellena hasta ser
   * cuadrada. Devuelve el recorte (Mat nuevo), la caja ampliada y el desplazamiento
   * entre coordenadas del recorte y de `image`.
   */
  private cropAndPad(image: Mat, box: number[], forRotation: boolean) {
    const cv = this.cv;
    const shiftY = forRotation ? 0 : -0.4;
    const enlarge = forRotation ? 4 : 3;
    let [x1, y1, x2, y2] = box;
    const h0 = y2 - y1;
    y1 += shiftY * h0;
    y2 += shiftY * h0;
    const cx = (x1 + x2) / 2;
    const cy = (y1 + y2) / 2;
    const halfW = ((x2 - x1) * enlarge) / 2;
    const halfH = ((y2 - y1) * enlarge) / 2;
    const clip = (v: number, max: number) => Math.min(Math.max(Math.trunc(v), 0), max);
    x1 = clip(cx - halfW, image.cols);
    x2 = clip(cx + halfW, image.cols);
    y1 = clip(cy - halfH, image.rows);
    y2 = clip(cy + halfH, image.rows);
    const cw = x2 - x1;
    const ch = y2 - y1;
    if (cw <= 0 || ch <= 0) return null;

    const side = forRotation ? Math.trunc(Math.hypot(cw, ch)) : Math.max(cw, ch);
    const padW = side - cw;
    const padH = side - ch;
    const left = Math.floor(padW / 2);
    const top = Math.floor(padH / 2);
    const roi = image.roi(new cv.Rect(x1, y1, cw, ch));
    const out = new cv.Mat();
    try {
      cv.copyMakeBorder(roi, out, top, padH - top, left, padW - left, cv.BORDER_CONSTANT, new cv.Scalar(0, 0, 0, 0));
    } finally {
      roi.delete();
    }
    return { image: out, box: [x1, y1, x2, y2], bias: { x: x1 - left, y: y1 - top } };
  }

  private async estimateHand(rgb: Mat, palm: Palm): Promise<HandDetection | null> {
    const cv = this.cv;
    const first = this.cropAndPad(rgb, palm.box, true);
    if (!first) return null;
    const pad = first.bias;

    const rotated = new cv.Mat();
    const resized = new cv.Mat();
    let rotMat: Mat = null;
    let second: ReturnType<HandDetector["cropAndPad"]> = null;
    let blob: Mat = null;
    let angle: number;
    let m: number[];
    let outputs: Float32Array[];
    try {
      // Ángulo para dejar la mano vertical (muñeca abajo, dedo medio arriba).
      const lms = palm.landmarks.map((p) => ({ x: p.x - pad.x, y: p.y - pad.y }));
      const [bx1, by1, bx2, by2] = first.box;
      const center = { x: (bx1 + bx2) / 2 - pad.x, y: (by1 + by2) / 2 - pad.y };
      const p1 = lms[0];
      const p2 = lms[2];
      let radians = Math.PI / 2 - Math.atan2(-(p2.y - p1.y), p2.x - p1.x);
      radians -= 2 * Math.PI * Math.floor((radians + Math.PI) / (2 * Math.PI));
      angle = (radians * 180) / Math.PI;

      rotMat = cv.getRotationMatrix2D(new cv.Point(center.x, center.y), angle, 1.0);
      m = Array.from(rotMat.data64F as Float64Array);
      cv.warpAffine(first.image, rotated, rotMat, new cv.Size(first.image.cols, first.image.rows));

      const rx = lms.map((p) => m[0] * p.x + m[1] * p.y + m[2]);
      const ry = lms.map((p) => m[3] * p.x + m[4] * p.y + m[5]);
      second = this.cropAndPad(
        rotated,
        [Math.min(...rx), Math.min(...ry), Math.max(...rx), Math.max(...ry)],
        false,
      );
      if (!second) return null;

      cv.resize(second.image, resized, new cv.Size(HAND_SIZE, HAND_SIZE), 0, 0, cv.INTER_AREA);
      blob = cv.blobFromImage(resized, 1 / 255, new cv.Size(HAND_SIZE, HAND_SIZE), new cv.Scalar(0, 0, 0, 0), false, false);
      outputs = await this.handModel.run(blob);
    } finally {
      first.image.delete();
      rotated.delete();
      resized.delete();
      rotMat?.delete();
      second?.image.delete();
      blob?.delete();
    }

    const [raw, confOut, handednessOut] = outputs;
    const score = confOut[0];
    if (score < this.handScoreThreshold) return null;
    const isRight = handednessOut[0] > 0.5 !== this.mirroredInput;

    // Deshacer escala, rotación y recortes para volver a coordenadas del frame.
    const [sx1, sy1, sx2, sy2] = second.box;
    const s = Math.max(sx2 - sx1, sy2 - sy1) / HAND_SIZE;
    const rad = (angle * Math.PI) / 180;
    const cos = Math.cos(rad);
    const sin = Math.sin(rad);
    const c = { x: (sx1 + sx2) / 2, y: (sy1 + sy2) / 2 };
    // Inversa de la matriz afín [R | t]: R^T · (p - t).
    const tx = m[2];
    const ty = m[5];
    const origin = {
      x: m[0] * (c.x - tx) + m[3] * (c.y - ty),
      y: m[1] * (c.x - tx) + m[4] * (c.y - ty),
    };

    const landmarks: Point3D[] = [];
    for (let i = 0; i < 21; i++) {
      const x = (raw[i * 3] - HAND_SIZE / 2) * s;
      const y = (raw[i * 3 + 1] - HAND_SIZE / 2) * s;
      landmarks.push({
        x: cos * x - sin * y + origin.x + pad.x,
        y: sin * x + cos * y + origin.y + pad.y,
        z: raw[i * 3 + 2] * s,
      });
    }

    return {
      box: handBox(landmarks),
      landmarks,
      handedness: isRight ? "Right" : "Left",
      score,
      fingers: extendedFingers(landmarks),
    };
  }
}

/** Palma sintética a partir de los 21 puntos de una mano ya detectada. */
function palmFromLandmarks(lm: Point[]): Palm {
  const landmarks = PALM_LANDMARK_IDS.map((i) => ({ x: lm[i].x, y: lm[i].y }));
  const xs = landmarks.map((p) => p.x);
  const ys = landmarks.map((p) => p.y);
  return {
    box: [Math.min(...xs), Math.min(...ys), Math.max(...xs), Math.max(...ys)],
    landmarks,
    score: 1,
  };
}

function contains(b: Box, x: number, y: number): boolean {
  return x >= b.x && x <= b.x + b.width && y >= b.y && y <= b.y + b.height;
}

/** Si dos seguimientos convergen en la misma mano, conserva el de mayor confianza. */
function dedupeHands(hands: HandDetection[]): HandDetection[] {
  const toPalmBox = (b: Box): Palm["box"] => [b.x, b.y, b.x + b.width, b.y + b.height];
  const sorted = [...hands].sort((a, b) => b.score - a.score);
  const kept: HandDetection[] = [];
  for (const h of sorted) {
    if (kept.every((k) => iou(toPalmBox(k.box), toPalmBox(h.box)) < 0.5)) kept.push(h);
  }
  return kept;
}

/** Caja de la mano a partir de los puntos, desplazada y ampliada como en el Zoo. */
function handBox(lm: Point[]): Box {
  const xs = lm.map((p) => p.x);
  const ys = lm.map((p) => p.y);
  let x1 = Math.min(...xs);
  let y1 = Math.min(...ys);
  const x2 = Math.max(...xs);
  const y2 = Math.max(...ys);
  const w = x2 - x1;
  const h = y2 - y1;
  y1 -= 0.1 * h;
  const cx = x1 + w / 2;
  const cy = y1 + h / 2;
  x1 = cx - (w * 1.65) / 2;
  y1 = cy - (h * 1.65) / 2;
  return { x: x1, y: y1, width: w * 1.65, height: h * 1.65 };
}
