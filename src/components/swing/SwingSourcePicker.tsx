"use client";

import { useRef, useState, type DragEvent } from "react";
import { SWING_SAMPLES, viewName, type SampleClip } from "@/lib/samples";
import { LONG_CLIP_S } from "@/lib/swingSession";

interface Props {
  onSample: (sample: SampleClip) => void;
  onFile: (file: File) => void;
  onCamera: () => void;
}

/** The empty state: three equal ways in. */
export function SwingSourcePicker({ onSample, onFile, onCamera }: Props) {
  const inputRef = useRef<HTMLInputElement>(null);
  const [dragging, setDragging] = useState(false);
  const [rejected, setRejected] = useState<string | null>(null);

  const accept = (file: File | undefined) => {
    if (!file) return;
    if (!file.type.startsWith("video/")) {
      setRejected(`${file.name} is not a video file.`);
      return;
    }
    setRejected(null);
    onFile(file);
  };

  const onDrop = (e: DragEvent) => {
    e.preventDefault();
    setDragging(false);
    accept(e.dataTransfer.files[0]);
  };

  return (
    <section aria-labelledby="swing-title" className="mx-auto max-w-[1440px] px-4 pt-8 sm:px-6 sm:pt-12">
      <h1 id="swing-title" className="text-[26px] font-semibold leading-tight tracking-[-0.01em] [font-stretch:110%]">
        Golf swing
      </h1>
      <p className="mt-2 max-w-[60ch] text-muted">
        Finds the eight swing events in one video, then measures tempo and body positions at address, top and impact.
        Film face-on or down the line with the whole body in view.
      </p>

      <div className="mt-8 grid gap-4 lg:grid-cols-3">
        <div className="rounded-md border border-line bg-panel p-4">
          <h2 className="font-medium">Sample swing</h2>
          <div className="mt-3 grid grid-cols-2 gap-3">
            {SWING_SAMPLES.map((s) => (
              <button
                key={s.id}
                type="button"
                onClick={() => onSample(s)}
                className="group text-left"
                aria-label={`Analyse the ${viewName(s.view).toLowerCase()} sample swing`}
              >
                {/* eslint-disable-next-line @next/next/no-img-element -- small static poster, no optimisation needed */}
                <img
                  src={s.poster}
                  alt=""
                  width={480}
                  height={360}
                  className="aspect-[4/3] w-full rounded-sm border border-line object-cover group-hover:border-muted"
                />
                <span className="mt-2 block text-[14px]">{viewName(s.view)}</span>
                <span className="block text-[12px] text-faint">{s.credit.split(" (")[0]}</span>
              </button>
            ))}
          </div>
        </div>

        <div
          onDragOver={(e) => {
            e.preventDefault();
            setDragging(true);
          }}
          onDragLeave={() => setDragging(false)}
          onDrop={onDrop}
          className={`flex flex-col rounded-md border bg-panel p-4 ${dragging ? "border-ink" : "border-line border-dashed"}`}
        >
          <h2 className="font-medium">Your video</h2>
          <p className="mt-1 text-[14px] text-muted">
            One swing, whole body in frame. A clip longer than {LONG_CLIP_S} s is searched for swings and you pick one.
          </p>
          <div className="mt-auto pt-6">
            <button
              type="button"
              onClick={() => inputRef.current?.click()}
              className="rounded-sm bg-ink px-4 py-2 text-[14px] font-medium text-canvas hover:bg-white"
            >
              Choose a video
            </button>
            <span className="ml-3 text-[13px] text-faint">or drop it here</span>
            <input
              ref={inputRef}
              type="file"
              accept="video/*"
              className="sr-only"
              aria-label="Choose a swing video"
              onChange={(e) => accept(e.target.files?.[0])}
            />
            {rejected && (
              <p role="alert" className="mt-3 text-[13px] text-warn">
                {rejected}
              </p>
            )}
          </div>
        </div>

        <div className="flex flex-col rounded-md border border-line bg-panel p-4">
          <h2 className="font-medium">Camera</h2>
          <p className="mt-1 text-[14px] text-muted">
            Prop the phone at hip height with your whole body in view. Each swing is captured on its own once you finish.
          </p>
          <div className="mt-auto pt-6">
            <button
              type="button"
              onClick={onCamera}
              className="rounded-sm border border-line bg-raised px-4 py-2 text-[14px] font-medium hover:border-muted"
            >
              Use camera
            </button>
          </div>
        </div>
      </div>
    </section>
  );
}
