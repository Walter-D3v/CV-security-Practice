import VisionCamera from "@/components/VisionCamera";

export default function Home() {
  return (
    <main className="mx-auto flex w-full max-w-6xl flex-1 flex-col gap-6 px-4 py-8 sm:px-6">
      <header className="flex flex-col gap-1">
        <h1 className="text-2xl font-semibold tracking-tight">Reconocimiento de rostro y manos</h1>
        <p className="text-sm text-zinc-500">
          OpenCV.js en el navegador: YuNet para rostros y, para las manos, preprocesamiento con OpenCV e
          inferencia de los modelos de MediaPipe con onnxruntime-web. Cada tarea corre en su propio worker.
        </p>
      </header>
      <VisionCamera />
    </main>
  );
}
