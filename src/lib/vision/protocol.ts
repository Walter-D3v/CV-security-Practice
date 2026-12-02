import type { FaceDetection, HandDetection } from "./types";

/** Cada worker se especializa en una tarea; la UI corre ambos en paralelo. */
export type VisionTask = "face" | "hands";

/** Motor de inferencia para los modelos de manos. */
export type HandBackend = "ort" | "opencv";

/** Mensajes entre la UI y un worker de visión. */
export type WorkerRequest =
  | { type: "init"; origin: string; task: VisionTask; handBackend?: HandBackend }
  | { type: "frame"; id: number; image: ImageData }
  | { type: "reset" };

export interface TaskResult {
  faces?: FaceDetection[];
  hands?: HandDetection[];
  /** Tiempo de procesamiento del frame dentro del worker. */
  ms: number;
}

export type WorkerResponse =
  | { type: "progress"; message: string }
  | { type: "ready"; engine: string }
  | { type: "result"; id: number; result: TaskResult }
  | { type: "error"; message: string };

export const MODEL_FILES = {
  face: "face_detection_yunet_2023mar.onnx",
  palm: "palm_detection_nchw.onnx",
  hand: "handpose_estimation_nchw.onnx",
} as const;
