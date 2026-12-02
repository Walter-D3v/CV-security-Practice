/* eslint-disable @typescript-eslint/no-explicit-any */

// OpenCV.js no publica tipos para la build 5.x; tipamos el módulo como `any`
// y mantenemos tipos estrictos en los resultados que consume la UI.
export type CV = any;
export type Mat = any;

export interface Point {
  x: number;
  y: number;
}

export interface Point3D extends Point {
  /** Profundidad relativa a la muñeca (misma escala que x/y). */
  z: number;
}

export interface Box {
  x: number;
  y: number;
  width: number;
  height: number;
}

export interface FaceDetection {
  box: Box;
  /** Ojo derecho, ojo izquierdo, nariz, comisura derecha, comisura izquierda. */
  landmarks: Point[];
  score: number;
}

export type Handedness = "Left" | "Right";

export interface HandDetection {
  box: Box;
  /** 21 puntos según la topología de MediaPipe Hands (0 = muñeca). */
  landmarks: Point3D[];
  handedness: Handedness;
  score: number;
  /** Dedos extendidos [pulgar, índice, medio, anular, meñique]. */
  fingers: boolean[];
}

