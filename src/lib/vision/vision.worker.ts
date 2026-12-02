/// <reference lib="webworker" />
// Worker de visión. Cada instancia atiende una sola tarea (rostros o manos) para
// que ambas corran en paralelo en núcleos distintos sin bloquear la interfaz.

import { FaceDetector } from "./faceDetector";
import { HandDetector } from "./handDetector";
import { OpenCVModel, OrtModel, type InferenceModel, type OrtModule } from "./inference";
import { MODEL_FILES, type HandBackend, type VisionTask, type WorkerRequest, type WorkerResponse } from "./protocol";
import type { CV } from "./types";

declare const self: DedicatedWorkerGlobalScope;

let cv: CV = null;
let task: VisionTask | null = null;
let faceDetector: FaceDetector | null = null;
let handDetector: HandDetector | null = null;

const send = (msg: WorkerResponse) => self.postMessage(msg);

function errorMessage(err: unknown): string {
  // Las excepciones de OpenCV llegan como punteros numéricos al heap WASM.
  if (typeof err === "number" && cv?.exceptionFromPtr) return cv.exceptionFromPtr(err).msg;
  return err instanceof Error ? err.message : String(err);
}

/** Importa un script servido desde /public sin que el bundler lo procese. */
const importPublic = (url: string) => import(/* webpackIgnore: true */ /* turbopackIgnore: true */ url);

async function loadOpenCV(origin: string): Promise<CV> {
  await importPublic(new URL("/opencv/opencv.js", origin).href);
  const g = (self as unknown as { cv?: CV }).cv;
  // La build 5.x expone una Promise; las 4.x un módulo con onRuntimeInitialized.
  const mod = typeof g?.then === "function" ? await g : g;
  if (!mod) throw new Error("OpenCV.js no se registró en el worker");
  if (!mod.Mat) await new Promise<void>((resolve) => (mod.onRuntimeInitialized = resolve));
  return mod;
}

async function loadOrt(origin: string): Promise<OrtModule> {
  const ort = await importPublic(new URL("/ort/ort.wasm.min.mjs", origin).href);
  ort.env.wasm.wasmPaths = new URL("/ort/", origin).href;
  // Los hilos de WASM requieren aislamiento entre orígenes (cabeceras COOP/COEP).
  ort.env.wasm.numThreads = self.crossOriginIsolated
    ? Math.max(1, Math.min(4, Math.floor((navigator.hardwareConcurrency || 2) / 2)))
    : 1;
  return ort as OrtModule;
}

async function fetchModel(origin: string, file: string): Promise<Uint8Array> {
  const res = await fetch(new URL(`/models/${file}`, origin));
  if (!res.ok) throw new Error(`No se pudo descargar ${file} (${res.status}). ¿Ejecutaste "npm run models"?`);
  return new Uint8Array(await res.arrayBuffer());
}

/** Registra el modelo en el sistema de archivos virtual de OpenCV. */
function mountModel(file: string, data: Uint8Array) {
  cv.FS_createDataFile("/", file, data, true, false, false);
}

async function createHandModels(origin: string, backend: HandBackend): Promise<[InferenceModel, InferenceModel, string]> {
  const [palm, hand] = await Promise.all([fetchModel(origin, MODEL_FILES.palm), fetchModel(origin, MODEL_FILES.hand)]);
  if (backend === "ort") {
    try {
      send({ type: "progress", message: "Iniciando onnxruntime-web…" });
      const ort = await loadOrt(origin);
      const models = await Promise.all([OrtModel.create(ort, palm), OrtModel.create(ort, hand)]);
      const threads = (ort as unknown as { env: { wasm: { numThreads: number } } }).env.wasm.numThreads;
      return [models[0], models[1], `onnxruntime-web (WASM SIMD, ${threads} hilo${threads === 1 ? "" : "s"})`];
    } catch (err) {
      console.warn("onnxruntime-web no disponible, se usa OpenCV DNN:", err);
    }
  }
  mountModel(MODEL_FILES.palm, palm);
  mountModel(MODEL_FILES.hand, hand);
  return [new OpenCVModel(cv, MODEL_FILES.palm), new OpenCVModel(cv, MODEL_FILES.hand), "OpenCV DNN"];
}

async function init(msg: Extract<WorkerRequest, { type: "init" }>) {
  task = msg.task;
  send({ type: "progress", message: "Cargando OpenCV.js (WASM)…" });
  cv = await loadOpenCV(msg.origin);

  send({ type: "progress", message: "Descargando modelos…" });
  if (task === "face") {
    mountModel(MODEL_FILES.face, await fetchModel(msg.origin, MODEL_FILES.face));
    faceDetector = new FaceDetector(cv, MODEL_FILES.face);
    send({ type: "ready", engine: "OpenCV FaceDetectorYN" });
  } else {
    const [palm, hand, engine] = await createHandModels(msg.origin, msg.handBackend ?? "ort");
    // La UI envía frames espejados (vista selfie).
    handDetector = new HandDetector(cv, palm, hand, { mirroredInput: true });
    send({ type: "ready", engine });
  }
}

async function processFrame(msg: Extract<WorkerRequest, { type: "frame" }>) {
  const mat = cv.matFromImageData(msg.image);
  try {
    const t = performance.now();
    if (task === "face" && faceDetector) {
      const faces = faceDetector.detect(mat);
      send({ type: "result", id: msg.id, result: { faces, ms: performance.now() - t } });
    } else if (task === "hands" && handDetector) {
      const hands = await handDetector.detect(mat);
      send({ type: "result", id: msg.id, result: { hands, ms: performance.now() - t } });
    }
  } finally {
    mat.delete();
  }
}

self.onmessage = async (event: MessageEvent<WorkerRequest>) => {
  const msg = event.data;
  try {
    if (msg.type === "init") await init(msg);
    else if (msg.type === "frame") await processFrame(msg);
    else if (msg.type === "reset") handDetector?.reset();
  } catch (err) {
    send({ type: "error", message: errorMessage(err) });
  }
};
