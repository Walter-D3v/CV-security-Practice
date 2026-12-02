import { HAND_CONNECTIONS } from "./handDetector";
import type { FaceDetection, HandDetection } from "./types";

const FACE_COLOR = "#22d3ee";
const HAND_COLORS = { Left: "#a3e635", Right: "#f472b6" } as const;
const FINGER_TIPS = [4, 8, 12, 16, 20];

function label(ctx: CanvasRenderingContext2D, text: string, x: number, y: number, color: string) {
  ctx.font = "600 13px ui-sans-serif, system-ui, sans-serif";
  const w = ctx.measureText(text).width + 10;
  const top = Math.max(0, y - 20);
  ctx.fillStyle = color;
  ctx.fillRect(x, top, w, 20);
  ctx.fillStyle = "#0a0a0a";
  ctx.fillText(text, x + 5, top + 14);
}

export function drawFaces(ctx: CanvasRenderingContext2D, faces: FaceDetection[]) {
  for (const face of faces) {
    const { x, y, width, height } = face.box;
    ctx.strokeStyle = FACE_COLOR;
    ctx.lineWidth = 2;
    ctx.strokeRect(x, y, width, height);
    ctx.fillStyle = FACE_COLOR;
    for (const p of face.landmarks) {
      ctx.beginPath();
      ctx.arc(p.x, p.y, 3, 0, Math.PI * 2);
      ctx.fill();
    }
    label(ctx, `Rostro ${(face.score * 100).toFixed(0)}%`, x, y, FACE_COLOR);
  }
}

/** @param subtle esqueleto tenue y sin etiqueta (modo dibujo). */
export function drawHands(ctx: CanvasRenderingContext2D, hands: HandDetection[], subtle = false) {
  ctx.save();
  if (subtle) ctx.globalAlpha = 0.3;
  for (const hand of hands) {
    const color = HAND_COLORS[hand.handedness];
    const lm = hand.landmarks;
    ctx.strokeStyle = color;
    ctx.lineWidth = 3;
    ctx.lineCap = "round";
    for (const [a, b] of HAND_CONNECTIONS) {
      ctx.beginPath();
      ctx.moveTo(lm[a].x, lm[a].y);
      ctx.lineTo(lm[b].x, lm[b].y);
      ctx.stroke();
    }
    lm.forEach((p, i) => {
      const isTip = FINGER_TIPS.includes(i);
      ctx.beginPath();
      ctx.arc(p.x, p.y, isTip ? 5 : 3.5, 0, Math.PI * 2);
      ctx.fillStyle = isTip ? "#ffffff" : color;
      ctx.fill();
    });
    if (subtle) continue;
    const up = hand.fingers.filter(Boolean).length;
    const side = hand.handedness === "Right" ? "derecha" : "izquierda";
    // Etiqueta bajo la muñeca: la caja ampliada suele salirse por arriba del frame.
    const x = Math.max(0, Math.min(...lm.map((p) => p.x)));
    const y = Math.min(Math.max(...lm.map((p) => p.y)) + 28, ctx.canvas.height);
    label(ctx, `Mano ${side} · ${up} dedo${up === 1 ? "" : "s"}`, x, y, color);
  }
  ctx.restore();
}
