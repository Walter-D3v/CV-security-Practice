"use client";

export const BRUSH_COLORS = ["#f43f5e", "#f59e0b", "#22c55e", "#3b82f6", "#a855f7", "#ffffff"];

interface Props {
  enabled: boolean;
  onEnabledChange(v: boolean): void;
  color: string;
  onColorChange(c: string): void;
  width: number;
  onWidthChange(w: number): void;
  canUndo: boolean;
  onUndo(): void;
  onClear(): void;
  canSave: boolean;
  onSave(): void;
}

const GESTURES = [
  { icon: "☝️", text: "Índice arriba: dibujar" },
  { icon: "✌️", text: "Índice + medio: mover sin dibujar" },
  { icon: "🖐️", text: "Mano abierta: borrar" },
  { icon: "✊", text: "Puño: pausa" },
];

export default function DrawingPanel(p: Props) {
  return (
    <div className="flex flex-col gap-3">
      <label className="flex cursor-pointer items-center justify-between text-sm">
        Modo dibujo
        <input
          type="checkbox"
          checked={p.enabled}
          onChange={(e) => p.onEnabledChange(e.target.checked)}
          className="h-4 w-4 accent-zinc-900 dark:accent-zinc-100"
        />
      </label>

      {p.enabled && (
        <>
          <ul className="flex flex-col gap-1 rounded-lg bg-zinc-100 p-2.5 text-xs text-zinc-600 dark:bg-zinc-900 dark:text-zinc-400">
            {GESTURES.map((g) => (
              <li key={g.text} className="flex items-center gap-2">
                <span aria-hidden>{g.icon}</span>
                {g.text}
              </li>
            ))}
          </ul>

          <div className="flex items-center justify-between gap-1" role="radiogroup" aria-label="Color del trazo">
            {BRUSH_COLORS.map((c) => (
              <button
                key={c}
                role="radio"
                aria-checked={p.color === c}
                aria-label={`Color ${c}`}
                onClick={() => p.onColorChange(c)}
                className={`h-7 w-7 rounded-full border border-zinc-300 transition dark:border-zinc-700 ${
                  p.color === c ? "ring-2 ring-zinc-900 ring-offset-2 dark:ring-zinc-100 dark:ring-offset-zinc-950" : ""
                }`}
                style={{ backgroundColor: c }}
              />
            ))}
          </div>

          <label className="flex items-center gap-3 text-sm">
            Grosor
            <input
              type="range"
              min={2}
              max={30}
              value={p.width}
              onChange={(e) => p.onWidthChange(Number(e.target.value))}
              className="flex-1 accent-zinc-900 dark:accent-zinc-100"
            />
            <span className="w-8 text-right tabular-nums text-zinc-500">{p.width}</span>
          </label>
        </>
      )}

      <div className="grid grid-cols-3 gap-2">
        <ToolButton onClick={p.onUndo} disabled={!p.canUndo}>
          Deshacer
        </ToolButton>
        <ToolButton onClick={p.onClear} disabled={!p.canUndo}>
          Limpiar
        </ToolButton>
        <ToolButton onClick={p.onSave} disabled={!p.canSave}>
          Guardar
        </ToolButton>
      </div>
    </div>
  );
}

function ToolButton({ children, ...props }: React.ButtonHTMLAttributes<HTMLButtonElement>) {
  return (
    <button
      {...props}
      className="rounded-lg border border-zinc-300 px-2 py-1.5 text-xs font-medium transition hover:bg-zinc-100 disabled:cursor-not-allowed disabled:opacity-40 dark:border-zinc-700 dark:hover:bg-zinc-900"
    >
      {children}
    </button>
  );
}
