import type { CV, FaceDetection, Mat } from "./types";

export interface FaceDetectorOptions {
  scoreThreshold?: number;
  nmsThreshold?: number;
  topK?: number;
  /** Ancho máximo al que se reduce el frame antes de inferir (velocidad). */
  maxInputWidth?: number;
}

/**
 * Detector de rostros basado en YuNet (cv.FaceDetectorYN).
 * Devuelve la caja, 5 puntos faciales y la confianza de cada rostro.
 */
export class FaceDetector {
  private readonly cv: CV;
  private readonly detector: Mat;
  private readonly maxInputWidth: number;
  private inputW = 0;
  private inputH = 0;

  constructor(cv: CV, modelPath: string, options: FaceDetectorOptions = {}) {
    this.cv = cv;
    this.maxInputWidth = options.maxInputWidth ?? 240;
    this.detector = new cv.FaceDetectorYN(
      modelPath,
      "",
      new cv.Size(320, 320),
      options.scoreThreshold ?? 0.8,
      options.nmsThreshold ?? 0.3,
      options.topK ?? 20,
    );
  }

  /** @param rgba frame CV_8UC4 (por ejemplo, de cv.matFromImageData). */
  detect(rgba: Mat): FaceDetection[] {
    const cv = this.cv;
    const scale = Math.min(1, this.maxInputWidth / rgba.cols);
    const w = Math.round(rgba.cols * scale);
    const h = Math.round(rgba.rows * scale);

    const bgr = new cv.Mat();
    const small = new cv.Mat();
    const faces = new cv.Mat();
    try {
      cv.cvtColor(rgba, bgr, cv.COLOR_RGBA2BGR);
      const input = scale < 1 ? small : bgr;
      if (scale < 1) cv.resize(bgr, small, new cv.Size(w, h), 0, 0, cv.INTER_AREA);

      if (w !== this.inputW || h !== this.inputH) {
        this.detector.setInputSize(new cv.Size(w, h));
        this.inputW = w;
        this.inputH = h;
      }
      this.detector.detect(input, faces);

      // Cada fila: x, y, w, h, 5 × (x, y) puntos faciales, score.
      const out: FaceDetection[] = [];
      const d = faces.data32F;
      for (let i = 0; i < faces.rows; i++) {
        const r = i * 15;
        const landmarks = [];
        for (let k = 0; k < 5; k++) {
          landmarks.push({ x: d[r + 4 + k * 2] / scale, y: d[r + 5 + k * 2] / scale });
        }
        out.push({
          box: { x: d[r] / scale, y: d[r + 1] / scale, width: d[r + 2] / scale, height: d[r + 3] / scale },
          landmarks,
          score: d[r + 14],
        });
      }
      return out;
    } finally {
      bgr.delete();
      small.delete();
      faces.delete();
    }
  }

  dispose(): void {
    this.detector.delete();
  }
}
