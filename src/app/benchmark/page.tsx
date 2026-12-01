import type { Metadata } from "next";
import type { ReactNode } from "react";
import { BenchmarkLive } from "@/components/benchmark/BenchmarkLive";
import { BENCHMARK, num, PENDING, pct } from "@/lib/benchmark";
import { EVENT_LABELS } from "@/lib/swingDisplay";
import type { SwingEventName } from "@/engine";

export const metadata: Metadata = { title: "Benchmark · Motionlab" };

function Cell({ children, pending }: { children: ReactNode; pending?: boolean }) {
  return <td className={`num py-2 pr-4 ${pending ? "text-faint" : ""}`}>{children}</td>;
}

function Table({ caption, head, rows }: { caption: string; head: string[]; rows: ReactNode[][] }) {
  return (
    <div className="overflow-x-auto">
      <table className="w-full min-w-[28rem] text-left text-[14px]">
        <caption className="mb-2 text-left text-[15px] font-medium">{caption}</caption>
        <thead>
          <tr className="border-b border-line text-[13px] text-muted">
            {head.map((h) => (
              <th key={h} className="py-2 pr-4 font-normal">
                {h}
              </th>
            ))}
          </tr>
        </thead>
        <tbody className="divide-y divide-line">
          {rows.map((r, i) => (
            <tr key={i}>
              {r.map((c, j) => (
                <Cell key={j} pending={c === PENDING || c === null}>
                  {c ?? PENDING}
                </Cell>
              ))}
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  );
}

const eventLabel = (e: string) => EVENT_LABELS[e as SwingEventName] ?? e;

export default function BenchmarkPage() {
  const b = BENCHMARK;
  return (
    <main className="mx-auto max-w-[1040px] space-y-10 px-4 pt-8 sm:px-6">
      <header>
        <h1 className="text-[26px] font-semibold leading-tight tracking-[-0.01em] [font-stretch:110%]">Benchmark</h1>
        <p className="mt-2 max-w-[65ch] text-muted">
          How well the swing events are found, measured offline on a public dataset, and how fast the models run, measured
          live in your browser.
        </p>
      </header>

      <section aria-labelledby="dataset-title" className="space-y-3">
        <h2 id="dataset-title" className="text-[17px] font-medium">
          Dataset and protocol
        </h2>
        <dl className="grid grid-cols-[8rem_1fr] gap-y-1 text-[14px]">
          <dt className="text-muted">Dataset</dt>
          <dd>
            {b.dataset.url ? (
              <a className="underline underline-offset-2" href={b.dataset.url} target="_blank" rel="noreferrer">
                {b.dataset.name ?? PENDING}
              </a>
            ) : (
              (b.dataset.name ?? PENDING)
            )}
          </dd>
          <dt className="text-muted">Clips</dt>
          <dd className={`num ${b.dataset.clips === null ? "text-faint" : ""}`}>{num(b.dataset.clips)}</dd>
          <dt className="text-muted">Licence</dt>
          <dd className={b.dataset.licence ? "" : "text-faint"}>{b.dataset.licence ?? PENDING}</dd>
          <dt className="text-muted">Pose model</dt>
          <dd>{b.pose.model ?? PENDING}</dd>
        </dl>
        <p className={`max-w-[70ch] text-[14px] ${b.protocol ? "text-muted" : "text-faint"}`}>{b.protocol ?? `Protocol: ${PENDING}.`}</p>
      </section>

      <Table
        caption="Event detection"
        head={["Model", "PCE", "Parameters", "Input", "Note"]}
        rows={b.models.map((m) => [
          m.sourceUrl ? (
            <a className="underline underline-offset-2" href={m.sourceUrl} target="_blank" rel="noreferrer">
              {m.name}
            </a>
          ) : (
            m.name
          ),
          pct(m.pce),
          m.params === null ? PENDING : num(m.params),
          m.input,
          m.note ?? "",
        ])}
      />

      <div className="grid grid-cols-1 gap-10 md:grid-cols-2">
        <Table
          caption="Per event"
          head={["Event", "PCE", "Mean error (frames)"]}
          rows={b.perEvent.map((e) => [eventLabel(e.event), pct(e.pce), num(e.maeFrames, 2)])}
        />
        <div className="space-y-10">
          <Table caption="By camera view" head={["View", "PCE"]} rows={b.byView.map((v) => [v.view, pct(v.pce)])} />
          <Table caption="By playback speed" head={["Clips", "PCE"]} rows={b.bySpeed.map((s) => [s.label, pct(s.pce)])} />
        </div>
      </div>

      <BenchmarkLive />

      <section aria-labelledby="method-title" className="space-y-2 text-[14px] text-muted">
        <h2 id="method-title" className="text-[17px] font-medium text-ink">
          Method and limits
        </h2>
        <p className="max-w-[70ch]">
          PCE is the percentage of events placed within a tolerance of the hand-labelled frame, as defined with GolfDB. The
          event model reads only pose landmarks, never pixels, so its accuracy is bounded by the pose model.
        </p>
        <p className="max-w-[70ch]">
          The live timings depend on this browser, its GPU and whatever else is running; they are one measurement, not a
          specification. Rotations measured from a single camera are estimates and depend on the camera view.
        </p>
        {b.notes.map((n) => (
          <p key={n} className="max-w-[70ch]">
            {n}
          </p>
        ))}
      </section>
    </main>
  );
}
