"use client";

import { useCallback, useEffect, useRef, useState } from "react";
import DrawingPanel, { BRUSH_COLORS } from "@/components/DrawingPanel";
import { AirCanvas, drawCursors, GESTURE_LABEL, renderStrokes, type PenCursor } from "@/lib/drawing/airCanvas";
import { drawFaces, drawHands } from "@/lib/vision/draw";
import { VisionPipeline, type PipelineStatus } from "@/lib/vision/pipeline";
import type { TaskResult, VisionTask } from "@/lib/vision/protocol";
import type { FaceDetection, HandDetection } from "@/lib/vision/types";

const FINGER_NAMES = ["Pulgar", "Índice", "Medio", "Anular", "Meñique"];
const TASKS: VisionTask[] = ["face", "hands"];
const TASK_LABEL: Record<VisionTask, string> = { face: "Rostros", hands: "Manos" };

interface TaskStats {
  fps: number;
  ms: number;
}

const LOADING: PipelineStatus = { kind: "loading", message: "Iniciando…" };

export default function VisionCamera() {
  const videoRef = useRef<HTMLVideoElement>(null);
  const overlayRef = useRef<HTMLCanvasElement>(null);
  const captureRef = useRef<HTMLCanvasElement | null>(null);
  const streamRef = useRef<MediaStream | null>(null);
  const pipelinesRef = useRef<Partial<Record<VisionTask, VisionPipeline>>>({});
  // Últimos resultados de cada tarea; el overlay combina ambos.
  const facesRef = useRef<FaceDetection[]>([]);
  const handsRef = useRef<HandDetection[]>([]);
  // Dibujo en el aire.
  const drawCanvasRef = useRef<HTMLCanvasElement>(null);
  const airRef = useRef<AirCanvas | null>(null);
  const cursorsRef = useRef<PenCursor[]>([]);
  const drawModeRef = useRef(false);
  const brushRef = useRef({ color: BRUSH_COLORS[0], width: 8 });

  const [status, setStatus] = useState<Record<VisionTask, PipelineStatus>>({ face: LOADING, hands: LOADING });
  const [enabled, setEnabled] = useState<Record<VisionTask, boolean>>({ face: true, hands: true });
  const [cameraOn, setCameraOn] = useState(false);
  const [cameraError, setCameraError] = useState<string | null>(null);
  const [faces, setFaces] = useState<FaceDetection[]>([]);
  const [hands, setHands] = useState<HandDetection[]>([]);
  const [stats, setStats] = useState<Partial<Record<VisionTask, TaskStats>>>({});
  const [drawMode, setDrawMode] = useState(false);
  const [brushColor, setBrushColor] = useState(BRUSH_COLORS[0]);
  const [brushWidth, setBrushWidth] = useState(8);
  const [strokeCount, setStrokeCount] = useState(0);
  const [cursors, setCursors] = useState<PenCursor[]>([]);

  useEffect(() => {
    drawModeRef.current = drawMode;
    brushRef.current = { color: brushColor, width: brushWidth };
  }, [drawMode, brushColor, brushWidth]);

  /** Frame actual de la webcam, espejado (vista selfie), o null si aún no hay video. */
  const captureFrame = useCallback((): ImageData | null => {
    const video = videoRef.current;
    if (!video || video.readyState < 2) return null;
    const w = video.videoWidth;
    const h = video.videoHeight;
    const canvas = (captureRef.current ??= document.createElement("canvas"));
    if (canvas.width !== w || canvas.height !== h) {
      canvas.width = w;
      canvas.height = h;
    }
    const ctx = canvas.getContext("2d", { willReadFrequently: true })!;
    // Las coordenadas quedan en el mismo espacio que el video mostrado (espejado).
    // El worker de manos usa mirroredInput: true para no invertir la lateralidad.
    ctx.setTransform(-1, 0, 0, 1, w, 0);
    ctx.drawImage(video, 0, 0, w, h);
    ctx.setTransform(1, 0, 0, 1, 0, 0);
    return ctx.getImageData(0, 0, w, h);
  }, []);

  const redraw = useCallback(() => {
    const canvas = overlayRef.current;
    const video = videoRef.current;
    if (!canvas || !video || !fitToVideo(canvas, video)) return;
    const ctx = canvas.getContext("2d")!;
    ctx.clearRect(0, 0, canvas.width, canvas.height);
    drawFaces(ctx, facesRef.current);
    drawHands(ctx, handsRef.current, drawModeRef.current);
    drawCursors(ctx, cursorsRef.current);
  }, []);

  /** Redibuja la capa de trazos (vectores) completa. */
  const renderDrawing = useCallback(() => {
    const canvas = drawCanvasRef.current;
    const video = videoRef.current;
    if (!canvas || !video || !airRef.current || !fitToVideo(canvas, video)) return;
    renderStrokes(canvas.getContext("2d")!, airRef.current.strokes);
    setStrokeCount(airRef.current.strokes.length);
  }, []);

  const clearTask = useCallback(
    (task: VisionTask) => {
      if (task === "face") {
        facesRef.current = [];
        setFaces([]);
      } else {
        handsRef.current = [];
        setHands([]);
        // Sin manos no hay lápiz: se cierran los trazos en curso.
        airRef.current?.release();
        cursorsRef.current = [];
      }
      setStats((s) => ({ ...s, [task]: undefined }));
      redraw();
    },
    [redraw],
  );

  // Un worker por tarea, creados una sola vez: corren en paralelo en núcleos distintos.
  useEffect(() => {
    const pipelines = pipelinesRef.current;
    for (const task of TASKS) {
      pipelines[task] = new VisionPipeline(task, {
        onStatus: (st) => setStatus((s) => ({ ...s, [task]: st })),
        onResult: (result: TaskResult, fps) => {
          if (result.faces) {
            facesRef.current = result.faces;
            setFaces(result.faces);
          }
          if (result.hands) {
            handsRef.current = result.hands;
            setHands(result.hands);
            if (drawModeRef.current) {
              cursorsRef.current = (airRef.current ??= new AirCanvas()).update(result.hands, brushRef.current);
              setCursors(cursorsRef.current);
              renderDrawing();
            }
          }
          setStats((s) => ({ ...s, [task]: { fps, ms: result.ms } }));
          redraw();
        },
      });
    }
    return () => {
      for (const task of TASKS) pipelines[task]?.terminate();
      pipelinesRef.current = {};
    };
  }, [redraw, renderDrawing]);

  const toggleDrawMode = useCallback(
    (on: boolean) => {
      setDrawMode(on);
      drawModeRef.current = on;
      if (!on) {
        airRef.current?.release();
        cursorsRef.current = [];
        setCursors([]);
        redraw();
      }
    },
    [redraw],
  );

  const undo = useCallback(() => {
    airRef.current?.undo();
    renderDrawing();
  }, [renderDrawing]);

  const clearDrawing = useCallback(() => {
    airRef.current?.clear();
    renderDrawing();
  }, [renderDrawing]);

  /** Descarga un PNG con el frame actual (espejado) y el dibujo encima. */
  const saveImage = useCallback(() => {
    const video = videoRef.current;
    const drawing = drawCanvasRef.current;
    if (!video || !drawing || video.readyState < 2) return;
    const out = document.createElement("canvas");
    out.width = video.videoWidth;
    out.height = video.videoHeight;
    const ctx = out.getContext("2d")!;
    ctx.setTransform(-1, 0, 0, 1, out.width, 0);
    ctx.drawImage(video, 0, 0, out.width, out.height);
    ctx.setTransform(1, 0, 0, 1, 0, 0);
    ctx.drawImage(drawing, 0, 0);
    const link = document.createElement("a");
    link.download = `dibujo-${new Date().toISOString().replace(/[:.]/g, "-")}.png`;
    link.href = out.toDataURL("image/png");
    link.click();
  }, []);

  const setTaskEnabled = useCallback(
    (task: VisionTask, on: boolean) => {
      setEnabled((e) => ({ ...e, [task]: on }));
      const pipeline = pipelinesRef.current[task];
      if (!pipeline || !streamRef.current) return;
      if (on) pipeline.start(captureFrame);
      else {
        pipeline.stop();
        clearTask(task);
      }
    },
    [captureFrame, clearTask],
  );

  const stopCamera = useCallback(() => {
    for (const task of TASKS) {
      pipelinesRef.current[task]?.stop();
      clearTask(task);
    }
    streamRef.current?.getTracks().forEach((t) => t.stop());
    streamRef.current = null;
    if (videoRef.current) videoRef.current.srcObject = null;
    setCameraOn(false);
  }, [clearTask]);

  const startCamera = useCallback(async () => {
    setCameraError(null);
    try {
      const stream = await navigator.mediaDevices.getUserMedia({
        video: { width: { ideal: 640 }, height: { ideal: 480 }, facingMode: "user" },
        audio: false,
      });
      streamRef.current = stream;
      const video = videoRef.current!;
      video.srcObject = stream;
      await video.play();
      if (video.readyState < 2) {
        await new Promise((resolve) => video.addEventListener("loadeddata", resolve, { once: true }));
      }
      setCameraOn(true);
      for (const task of TASKS) if (enabled[task]) pipelinesRef.current[task]?.start(captureFrame);
    } catch (err) {
      setCameraError(cameraErrorMessage(err));
    }
  }, [captureFrame, enabled]);

  // Liberar la cámara al desmontar.
  useEffect(() => () => streamRef.current?.getTracks().forEach((t) => t.stop()), []);

  const allReady = TASKS.every((t) => status[t].kind === "ready");
  const errors = TASKS.flatMap((t) => {
    const st = status[t];
    return st.kind === "error" ? [`${TASK_LABEL[t]}: ${st.message}`] : [];
  });
  const loadingMsg = TASKS.map((t) => status[t])
    .filter((s) => s.kind === "loading")
    .map((s) => (s.kind === "loading" ? s.message : ""))[0];

  return (
    <div className="grid w-full gap-6 lg:grid-cols-[minmax(0,1fr)_320px]">
      <section className="relative aspect-[4/3] w-full overflow-hidden rounded-2xl border border-zinc-200 bg-zinc-950 dark:border-zinc-800">
        <video
          ref={videoRef}
          playsInline
          muted
          className="absolute inset-0 h-full w-full -scale-x-100 object-contain"
        />
        <canvas ref={drawCanvasRef} className="pointer-events-none absolute inset-0 h-full w-full object-contain" />
        <canvas ref={overlayRef} className="pointer-events-none absolute inset-0 h-full w-full object-contain" />

        {!cameraOn && (
          <div className="absolute inset-0 flex flex-col items-center justify-center gap-4 p-6 text-center text-zinc-300">
            {errors.length > 0 ? (
              errors.map((e) => (
                <p key={e} className="max-w-md text-sm text-red-400">
                  Error al iniciar la visión — {e}
                </p>
              ))
            ) : !allReady ? (
              <>
                <Spinner />
                <p className="text-sm">{loadingMsg}</p>
              </>
            ) : (
              <>
                <p className="max-w-sm text-sm text-zinc-400">
                  El video se procesa localmente en tu navegador; no se envía a ningún servidor.
                </p>
                <button
                  onClick={startCamera}
                  className="rounded-full bg-white px-6 py-2.5 text-sm font-semibold text-zinc-900 transition hover:bg-zinc-200"
                >
                  Activar cámara
                </button>
              </>
            )}
            {cameraError && <p className="max-w-md text-sm text-red-400">{cameraError}</p>}
          </div>
        )}
      </section>

      <aside className="flex flex-col gap-4">
        <Panel title="Controles">
          <div className="flex flex-col gap-3">
            <Toggle label="Detectar rostros" checked={enabled.face} onChange={(v) => setTaskEnabled("face", v)} />
            <Toggle label="Detectar manos" checked={enabled.hands} onChange={(v) => setTaskEnabled("hands", v)} />
            {cameraOn && (
              <button
                onClick={stopCamera}
                className="mt-1 rounded-lg border border-zinc-300 px-3 py-2 text-sm font-medium transition hover:bg-zinc-100 dark:border-zinc-700 dark:hover:bg-zinc-900"
              >
                Detener cámara
              </button>
            )}
          </div>
        </Panel>

        <Panel title="Dibujo">
          <DrawingPanel
            enabled={drawMode}
            onEnabledChange={toggleDrawMode}
            color={brushColor}
            onColorChange={setBrushColor}
            width={brushWidth}
            onWidthChange={setBrushWidth}
            canUndo={strokeCount > 0}
            onUndo={undo}
            onClear={clearDrawing}
            canSave={cameraOn}
            onSave={saveImage}
          />
          {drawMode && (
            <p className="mt-3 rounded-lg border border-zinc-200 px-3 py-2 text-xs dark:border-zinc-800" aria-live="polite">
              {!enabled.hands ? (
                <span className="text-amber-600">Activa “Detectar manos” para dibujar.</span>
              ) : !cameraOn ? (
                <span className="text-zinc-500">Activa la cámara para empezar.</span>
              ) : hands.length === 0 ? (
                <span className="text-amber-600">No se detecta ninguna mano: muéstrala completa y con buena luz.</span>
              ) : (
                cursors.map((c) => (
                  <span key={c.hand} className="block">
                    Mano {c.hand === "Right" ? "derecha" : "izquierda"}: <strong>{GESTURE_LABEL[c.gesture]}</strong>
                  </span>
                ))
              )}
            </p>
          )}
        </Panel>

        <Panel title="Rendimiento">
          <div className="flex flex-col gap-2">
            {TASKS.map((task) => {
              const s = stats[task];
              const st = status[task];
              return (
                <div key={task} className="rounded-lg bg-zinc-100 px-3 py-2 dark:bg-zinc-900">
                  <div className="flex items-baseline justify-between text-sm">
                    <span className="font-medium">{TASK_LABEL[task]}</span>
                    <span className="tabular-nums">
                      {cameraOn && enabled[task] && s ? `${s.fps.toFixed(1)} FPS · ${s.ms.toFixed(0)} ms` : "—"}
                    </span>
                  </div>
                  <p className="mt-0.5 text-[11px] text-zinc-500">
                    {st.kind === "ready" ? st.engine : st.kind === "loading" ? st.message : "Error"}
                  </p>
                </div>
              );
            })}
          </div>
        </Panel>

        <Panel title="Detecciones">
          {faces.length === 0 && hands.length === 0 ? (
            <p className="text-sm text-zinc-500">{cameraOn ? "Nada detectado todavía." : "Activa la cámara para empezar."}</p>
          ) : (
            <ul className="flex flex-col gap-3 text-sm">
              {faces.map((f, i) => (
                <li key={`f${i}`} className="flex items-center justify-between">
                  <span className="flex items-center gap-2">
                    <span className="h-2.5 w-2.5 rounded-full bg-cyan-400" /> Rostro {i + 1}
                  </span>
                  <span className="tabular-nums text-zinc-500">{(f.score * 100).toFixed(0)}%</span>
                </li>
              ))}
              {hands.map((h, i) => (
                <li key={`h${i}`} className="flex flex-col gap-1.5">
                  <div className="flex items-center justify-between">
                    <span className="flex items-center gap-2">
                      <span
                        className={`h-2.5 w-2.5 rounded-full ${h.handedness === "Right" ? "bg-pink-400" : "bg-lime-400"}`}
                      />
                      Mano {h.handedness === "Right" ? "derecha" : "izquierda"}
                    </span>
                    <span className="tabular-nums text-zinc-500">
                      {h.fingers.filter(Boolean).length} dedo{h.fingers.filter(Boolean).length === 1 ? "" : "s"}
                    </span>
                  </div>
                  <div className="flex gap-1">
                    {h.fingers.map((up, k) => (
                      <span
                        key={k}
                        title={FINGER_NAMES[k]}
                        className={`flex-1 rounded px-1 py-0.5 text-center text-[10px] ${
                          up
                            ? "bg-zinc-900 text-white dark:bg-zinc-100 dark:text-zinc-900"
                            : "bg-zinc-100 text-zinc-400 dark:bg-zinc-900 dark:text-zinc-600"
                        }`}
                      >
                        {FINGER_NAMES[k]}
                      </span>
                    ))}
                  </div>
                </li>
              ))}
            </ul>
          )}
        </Panel>
      </aside>
    </div>
  );
}

/** Ajusta el canvas a la resolución del video. Devuelve false si aún no hay video. */
function fitToVideo(canvas: HTMLCanvasElement, video: HTMLVideoElement): boolean {
  if (!video.videoWidth) return false;
  if (canvas.width !== video.videoWidth || canvas.height !== video.videoHeight) {
    canvas.width = video.videoWidth;
    canvas.height = video.videoHeight;
  }
  return true;
}

function cameraErrorMessage(err: unknown): string {
  if (err instanceof DOMException) {
    if (err.name === "NotAllowedError") return "Permiso de cámara denegado. Habilítalo en la configuración del navegador.";
    if (err.name === "NotFoundError") return "No se encontró ninguna cámara.";
    if (err.name === "NotReadableError") return "La cámara está en uso por otra aplicación.";
  }
  return `No se pudo acceder a la cámara: ${err instanceof Error ? err.message : String(err)}`;
}

function Panel({ title, children }: { title: string; children: React.ReactNode }) {
  return (
    <div className="rounded-2xl border border-zinc-200 p-4 dark:border-zinc-800">
      <h2 className="mb-3 text-xs font-semibold uppercase tracking-wider text-zinc-500">{title}</h2>
      {children}
    </div>
  );
}

function Toggle({ label, checked, onChange }: { label: string; checked: boolean; onChange: (v: boolean) => void }) {
  return (
    <label className="flex cursor-pointer items-center justify-between text-sm">
      {label}
      <input
        type="checkbox"
        checked={checked}
        onChange={(e) => onChange(e.target.checked)}
        className="h-4 w-4 accent-zinc-900 dark:accent-zinc-100"
      />
    </label>
  );
}

function Spinner() {
  return <div className="h-8 w-8 animate-spin rounded-full border-2 border-zinc-600 border-t-white" />;
}
