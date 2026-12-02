import type { CV, Mat } from "./types";

/**
 * Un modelo de red neuronal que recibe un blob NCHW de OpenCV (cv.blobFromImage)
 * y devuelve sus salidas como Float32Array, en el orden del grafo.
 *
 * Así el preprocesamiento (recortes, rotaciones, resize) sigue en OpenCV y solo
 * la inferencia cambia de motor.
 */
export interface InferenceModel {
  run(blob: Mat): Promise<Float32Array[]>;
  dispose(): void;
}

/** Inferencia con el módulo DNN de OpenCV.js (WASM sin SIMD ni hilos). */
export class OpenCVModel implements InferenceModel {
  private readonly cv: CV;
  private readonly net: Mat;

  constructor(cv: CV, modelPath: string) {
    this.cv = cv;
    this.net = cv.readNetFromONNX(modelPath);
  }

  async run(blob: Mat): Promise<Float32Array[]> {
    const cv = this.cv;
    this.net.setInput(blob);
    const names = this.net.getUnconnectedOutLayersNames();
    const mats = new cv.MatVector();
    try {
      this.net.forward2(mats, names);
      const result: Float32Array[] = [];
      for (let i = 0; i < mats.size(); i++) {
        const m = mats.get(i);
        result.push(Float32Array.from(m.data32F));
        m.delete();
      }
      return result;
    } finally {
      mats.delete();
      names.delete();
    }
  }

  dispose(): void {
    this.net.delete();
  }
}

/** Subconjunto de la API de onnxruntime-web que usamos (se carga en tiempo de ejecución). */
export interface OrtModule {
  Tensor: new (type: "float32", data: Float32Array, dims: readonly number[]) => unknown;
  InferenceSession: {
    create(model: Uint8Array, options?: { executionProviders?: string[]; graphOptimizationLevel?: string }): Promise<OrtSession>;
  };
}

interface OrtSession {
  inputNames: readonly string[];
  outputNames: readonly string[];
  run(feeds: Record<string, unknown>): Promise<Record<string, { data: unknown }>>;
  release(): Promise<void>;
}

/** Inferencia con onnxruntime-web (WASM con SIMD y, si hay aislamiento, hilos). */
export class OrtModel implements InferenceModel {
  private readonly ort: OrtModule;
  private readonly session: OrtSession;

  private constructor(ort: OrtModule, session: OrtSession) {
    this.ort = ort;
    this.session = session;
  }

  static async create(ort: OrtModule, model: Uint8Array, executionProviders: string[] = ["wasm"]): Promise<OrtModel> {
    const session = await ort.InferenceSession.create(model, { executionProviders, graphOptimizationLevel: "all" });
    return new OrtModel(ort, session);
  }

  async run(blob: Mat): Promise<Float32Array[]> {
    // Copia: el buffer de OpenCV vive en su heap WASM y el blob se libera después.
    const data = Float32Array.from(blob.data32F as Float32Array);
    const dims = blob.matSize as number[];
    const input = new this.ort.Tensor("float32", data, dims);
    const out = await this.session.run({ [this.session.inputNames[0]]: input });
    return this.session.outputNames.map((name) => out[name].data as Float32Array);
  }

  dispose(): void {
    void this.session.release();
  }
}
