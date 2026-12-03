// Prepara los assets de visión que la app sirve desde /public:
//   1. Copia opencv.js (build WASM de @techstark/opencv-js) a public/opencv/
//      y el runtime de onnxruntime-web a public/ort/.
//   2. Descarga los modelos ONNX del OpenCV Model Zoo a public/models/.
//   3. Convierte los modelos de manos de entrada NHWC a NCHW, porque OpenCV.js
//      no permite crear tensores 4D arbitrarios pero sí NCHW con cv.blobFromImage.
//
// Es idempotente: si un archivo ya existe no se vuelve a descargar ni generar.
// Uso: node scripts/prepare-models.mjs [--force],

import { createRequire } from "node:module";
import { copyFile, mkdir, readFile, writeFile, access } from "node:fs/promises";
import path from "node:path";
import { fileURLToPath } from "node:url";

const require = createRequire(import.meta.url);
const { onnx } = require("onnx-proto");

const root = path.resolve(path.dirname(fileURLToPath(import.meta.url)), "..");
const publicDir = path.join(root, "public");
const modelsDir = path.join(publicDir, "models");
const opencvDir = path.join(publicDir, "opencv");
const ortDir = path.join(publicDir, "ort");
const ORT_FILES = ["ort.wasm.min.mjs", "ort-wasm-simd-threaded.mjs", "ort-wasm-simd-threaded.wasm"];
const force = process.argv.includes("--force");

const ZOO = "https://media.githubusercontent.com/media/opencv/opencv_zoo/main/models";

const MODELS = [
  {
    file: "face_detection_yunet_2023mar.onnx",
    url: `${ZOO}/face_detection_yunet/face_detection_yunet_2023mar.onnx`,
  },
  {
    file: "palm_detection_mediapipe_2023feb.onnx",
    url: `${ZOO}/palm_detection_mediapipe/palm_detection_mediapipe_2023feb.onnx`,
    nchw: "palm_detection_nchw.onnx",
  },
  {
    file: "handpose_estimation_mediapipe_2023feb.onnx",
    url: `${ZOO}/handpose_estimation_mediapipe/handpose_estimation_mediapipe_2023feb.onnx`,
    nchw: "handpose_estimation_nchw.onnx",
  },
];

const exists = (p) => access(p).then(() => true, () => false);

async function download(url, dest) {
  const res = await fetch(url);
  if (!res.ok) throw new Error(`Descarga fallida ${res.status} ${url}`);
  const buf = Buffer.from(await res.arrayBuffer());
  // Git LFS devuelve un puntero de texto si la URL no es la de "media".
  if (buf.subarray(0, 40).toString().startsWith("version https://git-lfs")) {
    throw new Error(`Se recibió un puntero LFS en lugar del modelo: ${url}`);
  }
  await writeFile(dest, buf);
  console.log(`  ↓ ${path.basename(dest)} (${(buf.length / 1024).toFixed(0)} KB)`);
}

// Los modelos MediaPipe exportados desde TFLite empiezan con un Transpose
// NHWC->NCHW. Lo eliminamos y declaramos la entrada directamente como NCHW.
async function toNchw(src, dest) {
  const model = onnx.ModelProto.decode(await readFile(src));
  const g = model.graph;
  const input = g.input[0];
  const first = g.node[0];
  if (first.opType !== "Transpose" || first.input[0] !== input.name) {
    throw new Error(`${path.basename(src)}: el primer nodo no es el Transpose de entrada`);
  }
  const perm = first.attribute.find((a) => a.name === "perm")?.ints.map(Number);
  if (JSON.stringify(perm) !== "[0,3,1,2]") {
    throw new Error(`${path.basename(src)}: perm inesperado ${perm}`);
  }
  const dims = input.type.tensorType.shape.dim; // [N, H, W, C]
  const [n, h, w, c] = dims.map((d) => d.dimValue);
  input.type.tensorType.shape.dim = [n, c, h, w].map((v) => ({ dimValue: v }));
  // Los nodos que consumían la salida del Transpose ahora leen la entrada.
  const transposed = first.output[0];
  g.node.splice(0, 1);
  for (const node of g.node) {
    node.input = node.input.map((name) => (name === transposed ? input.name : name));
  }
  await writeFile(dest, onnx.ModelProto.encode(model).finish());
  console.log(`  ⇄ ${path.basename(dest)} (entrada NCHW 1x${c}x${h}x${w})`);
}

async function main() {
  await mkdir(modelsDir, { recursive: true });
  await mkdir(opencvDir, { recursive: true });

  const opencvDest = path.join(opencvDir, "opencv.js");
  if (force || !(await exists(opencvDest))) {
    await copyFile(require.resolve("@techstark/opencv-js/dist/opencv.js"), opencvDest);
    console.log("  ✓ opencv.js copiado a public/opencv/");
  }

  // onnxruntime-web: bundle ESM + runtime WASM (SIMD + hilos). Se sirve desde
  // /public y se carga con import() dinámico desde el worker, sin empaquetarse.
  await mkdir(ortDir, { recursive: true });
  const ortDist = path.join(root, "node_modules", "onnxruntime-web", "dist");
  for (const file of ORT_FILES) {
    const dest = path.join(ortDir, file);
    if (force || !(await exists(dest))) {
      await copyFile(path.join(ortDist, file), dest);
      console.log(`  ✓ ${file} copiado a public/ort/`);
    }
  }

  for (const m of MODELS) {
    const dest = path.join(modelsDir, m.file);
    if (force || !(await exists(dest))) await download(m.url, dest);
    if (m.nchw) {
      const nchwDest = path.join(modelsDir, m.nchw);
      if (force || !(await exists(nchwDest))) await toNchw(dest, nchwDest);
    }
  }
  console.log("Assets de visión listos.");
}

main().catch((err) => {
  console.error(err);
  process.exit(1);
});
