# CV Security Practice: reconocimiento de rostro y manos

Aplicación Next.js que detecta **rostros** y **manos** del usuario en tiempo real desde la webcam usando **OpenCV.js** (WebAssembly). Todo se procesa en el navegador y el video no sale del equipo.

- **Rostros**: YuNet (`cv.FaceDetectorYN` de OpenCV) → caja, 5 puntos faciales y confianza.
- **Manos**: modelos de MediaPipe del OpenCV Model Zoo → 21 puntos por mano, lateralidad
  (izquierda/derecha) y dedos extendidos. OpenCV prepara las imágenes (recortes, rotación,
  resize) y la red se ejecuta con `onnxruntime-web`. Si no está disponible, se usa el DNN de OpenCV.

## Dibujar con las manos

Activa **Modo dibujo** en el panel lateral. La punta del índice es el lápiz:

| Gesto | Acción |
| --- | --- |
| ☝️ Solo el índice arriba | Dibuja |
| ✌️ Índice + medio | Mueve el cursor sin dibujar |
| 🖐️ Mano abierta | Borra alrededor de la palma; el tamaño del borrador depende de lo cerca que esté la mano |
| ✊ Puño u otro gesto | Pausa |

El panel también tiene colores, grosor, **Deshacer**, **Limpiar** y **Guardar**, que descarga un PNG con el frame de la cámara y el dibujo encima.

- Puedes dibujar con las dos manos a la vez; cada una tiene su propio lápiz.
- Para que una lectura errónea de un solo frame no corte ni ensucie el trazo, el gesto tiene que repetirse en 2 resultados seguidos antes de cambiar.
- El trazo se suaviza con curvas, porque las manos se procesan a ~10 FPS.
- La lógica está en `src/lib/drawing/airCanvas.ts`, separada de React.
- Para que el trazo responda más rápido, desactiva **Detectar rostros**; así las manos tienen más CPU.

## Requisitos

- Node.js 20 o superior
- Un navegador con webcam. `getUserMedia` solo funciona en `localhost` o HTTPS.

## Uso

```bash
npm install
npm run dev        # ejecuta antes "npm run models" automáticamente
```

Abre http://localhost:3000 y pulsa **Activar cámara**.

La primera vez, `npm run models` hace tres cosas:

- copia `opencv.js` a `public/opencv/` y el runtime de `onnxruntime-web` a `public/ort/`;
- descarga los modelos ONNX a `public/models/`;
- genera las variantes NCHW de los modelos de manos.

Esos archivos no se versionan (están en `.gitignore`) y el script no repite pasos ya hechos. Para regenerarlo todo: `node scripts/prepare-models.mjs --force`.

| Script | Qué hace |
| --- | --- |
| `npm run dev` | Servidor de desarrollo |
| `npm run build` / `npm start` | Build y servidor de producción |
| `npm run models` | Prepara OpenCV.js, onnxruntime-web y los modelos |
| `npm run lint` / `npm run typecheck` | ESLint / TypeScript |

## Arquitectura

```
src/
├── app/page.tsx                  Página principal
├── components/
│   ├── VisionCamera.tsx          Cámara, capas (video, dibujo, overlay) y panel
│   └── DrawingPanel.tsx          Controles del modo dibujo
├── lib/drawing/airCanvas.ts      Gestos → trazos vectoriales, render y cursores
└── lib/vision/
    ├── pipeline.ts               VisionPipeline: un worker + su bucle de frames
    ├── vision.worker.ts          Worker: carga OpenCV (y ORT) e infiere una tarea
    ├── faceDetector.ts           YuNet (cv.FaceDetectorYN)
    ├── handDetector.ts           Palma → recorte rotado → 21 puntos + seguimiento
    ├── inference.ts              Motores de inferencia: OpenCV DNN / onnxruntime-web
    ├── draw.ts                   Dibujo del overlay (Canvas 2D)
    ├── protocol.ts               Mensajes UI ⇄ worker
    └── types.ts
scripts/prepare-models.mjs        Descarga y adapta los modelos y runtimes
```

Rostros y manos corren en **dos Web Workers en paralelo**, cada uno con su propio bucle:

1. Cada worker toma el frame actual de la webcam, **espejado** (vista selfie). El `ImageData` se transfiere al worker, no se copia.
2. El worker lo convierte a `cv.Mat` y ejecuta su detector.
3. La UI combina los últimos resultados de ambos en el overlay y el worker pide el siguiente frame. Cada worker procesa un solo frame a la vez, así que no se acumula retraso y cada tarea avanza a su propio ritmo.

### Detalles de implementación

- **OpenCV 5 en el navegador.** La build de `@techstark/opencv-js` 5.x ya no trae `CascadeClassifier` (Haar), así que los rostros se detectan con YuNet, que además es más preciso. Tampoco permite crear tensores 4D arbitrarios ni trae `NMSBoxes`. Por eso el script quita el `Transpose` NHWC→NCHW inicial de los modelos de manos, para alimentarlos con `cv.blobFromImage`, y el NMS está implementado en TypeScript.
- **Motores de inferencia intercambiables.** `HandDetector` recibe dos `InferenceModel`. `OrtModel` y `OpenCVModel` devuelven resultados idénticos en las fotos de prueba; ORT es entre 2,5 y 3 veces más rápido.
- **Hilos WASM.** `next.config.ts` envía las cabeceras COOP/COEP (`crossOriginIsolated`), y así ORT puede usar varios hilos (hasta 4). Si en el futuro cargas recursos de otros orígenes, deberán enviar `Cross-Origin-Resource-Policy`.
- **Seguimiento de manos.** Si hubo manos en el frame anterior, su región se calcula a partir de los 21 puntos previos y se omite el detector de palmas, que es la etapa más costosa. Cada 10 frames se buscan manos nuevas.
- **Lateralidad.** Con fotos de una mano derecha (palma visible) se comprobó que el modelo devuelve "Right" sobre la imagen sin espejar. Como la app espeja el frame, el worker usa `mirroredInput: true`.

## Rendimiento

Medido en Chrome (headless) con un i7-1360P y un frame de 640×480, con rostros y manos activos a la vez:

| Versión | Rostros | Manos |
| --- | --- | --- |
| Inicial (un worker, todo en OpenCV DNN, en serie) | ~3 FPS en total (80 + 190 ms por frame) | (mismo bucle) |
| Actual (dos workers, manos con ORT y 4 hilos, YuNet a 240 px) | **~9 FPS** (~95 ms) | **~10 FPS** (~75 ms) |

El video se muestra siempre a su velocidad normal; solo el overlay se actualiza a la velocidad de inferencia.

Por qué no va más rápido:

- La build de OpenCV.js no usa SIMD ni hilos, lo que afecta a YuNet y al preprocesamiento.
- Todo corre en la CPU.
- YuNet se ejecuta a 240 px de ancho (`maxInputWidth` en `FaceDetector`). Subirlo a 320 detecta rostros más lejanos a cambio de ~35 % más de tiempo.

El siguiente paso posible es WebGPU con `onnxruntime-web` para las manos. No está medido.

## Créditos y licencias de los modelos

- YuNet: [OpenCV Model Zoo](https://github.com/opencv/opencv_zoo/tree/main/models/face_detection_yunet) (MIT)
- Palm detection / Hand pose estimation (MediaPipe): [OpenCV Model Zoo](https://github.com/opencv/opencv_zoo/tree/main/models) (Apache 2.0)
- [onnxruntime-web](https://github.com/microsoft/onnxruntime) (MIT).
