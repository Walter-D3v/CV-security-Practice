import type { HandBackend, TaskResult, VisionTask, WorkerRequest, WorkerResponse } from "./protocol";

export type PipelineStatus =
  | { kind: "loading"; message: string }
  | { kind: "ready"; engine: string }
  | { kind: "error"; message: string };

export interface PipelineCallbacks {
  onStatus(status: PipelineStatus): void;
  onResult(result: TaskResult, fps: number): void;
}

/**
 * Un worker de visión con su propio bucle de frames. Mantiene como máximo un
 * frame en proceso: al recibir el resultado captura el siguiente, así que cada
 * tarea avanza a su propio ritmo sin acumular retraso.
 */
export class VisionPipeline {
  private readonly worker: Worker;
  private readonly callbacks: PipelineCallbacks;
  private capture: (() => ImageData | null) | null = null;
  private running = false;
  private busy = false;
  private frameId = 0;
  private lastResultAt = 0;
  private fps = 0;

  constructor(task: VisionTask, callbacks: PipelineCallbacks, handBackend: HandBackend = "ort") {
    this.callbacks = callbacks;
    this.worker = new Worker(new URL("./vision.worker.ts", import.meta.url), { type: "module" });
    this.worker.onmessage = (e: MessageEvent<WorkerResponse>) => this.handle(e.data);
    this.worker.onerror = (e) =>
      callbacks.onStatus({ kind: "error", message: e.message || "Error en el worker de visión" });
    callbacks.onStatus({ kind: "loading", message: "Iniciando…" });
    this.post({ type: "init", origin: self.location.origin, task, handBackend });
  }

  /** Empieza a procesar frames obtenidos con `capture`. */
  start(capture: () => ImageData | null): void {
    this.capture = capture;
    if (this.running) return;
    this.running = true;
    this.fps = 0;
    this.lastResultAt = performance.now();
    this.pump();
  }

  stop(): void {
    this.running = false;
    this.post({ type: "reset" });
  }

  terminate(): void {
    this.running = false;
    this.worker.terminate();
  }

  private post(msg: WorkerRequest, transfer: Transferable[] = []) {
    this.worker.postMessage(msg, transfer);
  }

  private pump = () => {
    if (!this.running || this.busy || !this.capture) return;
    const image = this.capture();
    if (!image) {
      requestAnimationFrame(this.pump);
      return;
    }
    this.busy = true;
    this.post({ type: "frame", id: ++this.frameId, image }, [image.data.buffer]);
  };

  private handle(msg: WorkerResponse) {
    switch (msg.type) {
      case "progress":
        this.callbacks.onStatus({ kind: "loading", message: msg.message });
        break;
      case "ready":
        this.callbacks.onStatus({ kind: "ready", engine: msg.engine });
        break;
      case "error":
        this.busy = false;
        this.running = false;
        this.callbacks.onStatus({ kind: "error", message: msg.message });
        break;
      case "result": {
        this.busy = false;
        if (!this.running) return;
        const now = performance.now();
        const dt = now - this.lastResultAt;
        this.lastResultAt = now;
        if (dt > 0) this.fps = this.fps === 0 ? 1000 / dt : this.fps * 0.8 + (1000 / dt) * 0.2;
        this.callbacks.onResult(msg.result, this.fps);
        requestAnimationFrame(this.pump);
        break;
      }
    }
  }
}
